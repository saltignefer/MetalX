// == Mixed ==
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

#define VM_UD_OFF 0u
#define VM_SRV_254 vm_root_buf(top, 8u)
#define VM_UAV_253 vm_root_buf(top, 16u)
#include <metal_raytracing>
struct VAsRef { raytracing::instance_acceleration_structure a; };
static inline raytracing::instance_acceleration_structure vm_heap_as(constant uchar* res, uint i) {
    constant VEntry* e = (constant VEntry*)(res + ulong(i) * 24ul);
    return ((device VAsRef*)e->va)->a;
}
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
uint v1_s;
uint v2_s;
uint v5_s;
uint v7, v10_0, v10_1, v10_2, v10_3, v16, v26, v35_4, v37, v41, v45_4, v55_4, v88, v90, v95, v99_4;
uint v102, v103, v113, v206, v114, v115, v116, v119, v733_4, v756_4, v775_4, v794_4, v914, v915, v916, v917;
uint v125, v128, v129, v133, v135_4, v138, v139, v148, v150, v151, v163, v165_4, v168, v169, v185_4, v192;
uint v197_4, v199, v268_4, v270, v272, v274, v276, v437_4, v447_4, v457_4, v279_4, v289_4, v299_4, v312_4, v322_4, v332_4;
uint v341, v349, v351_4, v354, v355, v364, v370_4, v380_4, v390_4, v399, v400, v401, v402, v403, v404, v405;
uint v406, v407, v408, v409, v410, v215, v207, v223, v227, v235, v237_4, v240, v241, v250, v255_4, v703;
uint v704, v705, v706, v918, v919, v920, v921, v922, v925, v926, v930, v934_4, v937, v938, v948, v949;
uint v952, v953, v965, v967_4, v970, v971, v987_4, v989, v994, v999_4, v1001, v1006, v1011_4, v1013, v1018, v1023_4;
uint v1025, v1029, v1087, v1088, v1089, v1090;
float v35_0, v35_1, v35_2, v35_3, v40, v42, v45_0, v45_1, v45_2, v45_3, v46, v48, v50, v52, v55_0, v55_1;
float v55_2, v55_3, v56, v58, v60, v62, v99_0, v99_1, v99_2, v99_3, v733_0, v733_1, v733_2, v733_3, v756_0, v756_1;
float v756_2, v756_3, v775_0, v775_1, v775_2, v775_3, v794_0, v794_1, v794_2, v794_3, v135_0, v135_1, v135_2, v135_3, v165_0, v165_1;
float v165_2, v165_3, v185_0, v185_1, v185_2, v185_3, v197_0, v197_1, v197_2, v197_3, v268_0, v268_1, v268_2, v268_3, v437_0, v437_1;
float v437_2, v437_3, v447_0, v447_1, v447_2, v447_3, v457_0, v457_1, v457_2, v457_3, v279_0, v279_1, v279_2, v279_3, v280, v282;
float v284, v286, v289_0, v289_1, v289_2, v289_3, v290, v292, v294, v296, v299_0, v299_1, v299_2, v299_3, v300, v302;
float v304, v306, v312_0, v312_1, v312_2, v312_3, v322_0, v322_1, v322_2, v322_3, v332_0, v332_1, v332_2, v332_3, v351_0, v351_1;
float v351_2, v351_3, v370_0, v370_1, v370_2, v370_3, v380_0, v380_1, v380_2, v380_3, v390_0, v390_1, v390_2, v390_3, v504, v505;
float v506, v507, v508, v509, v510, v511, v512, v513, v514, v515, v516, v517, v518, v519, v520, v521;
float v522, v523, v524, v525, v526, v527, v237_0, v237_1, v237_2, v237_3, v255_0, v255_1, v255_2, v255_3, v934_0, v934_1;
float v934_2, v934_3, v967_0, v967_1, v967_2, v967_3, v987_0, v987_1, v987_2, v987_3, v999_0, v999_1, v999_2, v999_3, v1011_0, v1011_1;
float v1011_2, v1011_3, v1023_0, v1023_1, v1023_2, v1023_3;
bool v104, v122, v712, v158, v356, v411, v502, v960;
VBuf vm_d0;
VBuf vm_d1;
VBuf vm_d2;
VBuf vm_d3;
VBuf vm_d4;
VBuf vm_d5;
VBuf vm_d6;
VBuf vm_d7;
VBuf vm_d8;
VBuf vm_d9;
VBuf vm_d10;
VBuf vm_d11;
    raytracing::intersection_query<raytracing::instancing, raytracing::triangle_data> vm_rq0;
    uint vm_j = 0u;
    (void)vm_j;
do {
v1_s = 0x0u;
v2_s = 0x0u;
v5_s = 0x0u;
v7 = vm_ltid.x;
{
uint vm_o = 0x1u * 16u;
uint4 vm_v = uint4(*(constant packed_uint4*)(top + VM_UD_OFF + vm_o));
v10_0 = vm_v.x;
v10_1 = vm_v.y;
v10_2 = vm_v.z;
v10_3 = vm_v.w;
}
const uint v11 = v10_0;
const uint v13 = v11 >> 0x5u;
const uint v15 = v10_1;
v16 = min(v13, v15);
const uint v22 = v11 + 0x20u;
const uint v23 = v22 >> 0x5u;
v26 = min(v23, v15);
const uint v33 = v7 << 0x6u;
vm_d0 = vm_heap_buf(res, v16);
{
VBuf vm_b = vm_d0;
ulong vm_o = ulong(v33);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v35_0 = as_type<float>(vm_v.x);
v35_1 = as_type<float>(vm_v.y);
v35_2 = as_type<float>(vm_v.z);
v35_3 = as_type<float>(vm_v.w);
v35_4 = 0u;
}
const float v36 = v35_0;
v37 = as_type<uint>(v36);
const float v38 = v35_1;
const uint v39 = as_type<uint>(v38);
v40 = v35_2;
v41 = as_type<uint>(v40);
v42 = v35_3;
const uint v44 = 0x10u + v33;
{
VBuf vm_b = vm_d0;
ulong vm_o = ulong(v44);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v45_0 = as_type<float>(vm_v.x);
v45_1 = as_type<float>(vm_v.y);
v45_2 = as_type<float>(vm_v.z);
v45_3 = as_type<float>(vm_v.w);
v45_4 = 0u;
}
v46 = v45_0;
v48 = v45_1;
v50 = v45_2;
v52 = v45_3;
const uint v54 = 0x20u + v33;
{
VBuf vm_b = vm_d0;
ulong vm_o = ulong(v54);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v55_0 = as_type<float>(vm_v.x);
v55_1 = as_type<float>(vm_v.y);
v55_2 = as_type<float>(vm_v.z);
v55_3 = as_type<float>(vm_v.w);
v55_4 = 0u;
}
v56 = v55_0;
v58 = v55_1;
v60 = v55_2;
v62 = v55_3;
const uint v64 = reverse_bits(0x1u);
const uint v75 = v64 & 0xffu;
const ulong v77 = ulong(v75);
const ulong v78 = v77 << 0x20ul;
const ulong v80 = v78 << 0x8ul;
const ulong v81 = ulong(v37);
const ulong v82 = ulong(v39);
const ulong v83 = v82 << 0x20ul;
const ulong v84 = v81 | v83;
const ulong v85 = v84 >> 0x3ul;
const ulong v86 = v85 << 0x6ul;
const ulong v87 = v80 + v86;
v88 = uint(v87);
const ulong v89 = v87 >> 0x20ul;
v90 = uint(v89);
const uint v91 = v88 >> 0x10u;
const uint v92 = v90 & 0xffu;
const uint v93 = v92 << 0x10u;
const uint v94 = v91 | v93;
v95 = min(v94, 0x1fffffu);
const uint v96 = v95 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v96);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v99_0 = as_type<float>(vm_v.x);
v99_1 = as_type<float>(vm_v.y);
v99_2 = as_type<float>(0u);
v99_3 = as_type<float>(0u);
v99_4 = 0u;
}
const float v100 = v99_0;
const float v101 = v99_1;
v102 = as_type<uint>(v100);
v103 = as_type<uint>(v101);
v104 = v102 != 0x0u;
const bool v105 = v102 == 0x0u;
v113 = v10_2;
v206 = v10_3;
if (!(v105)) {
break;
}
const uint v106 = v95 % 0xfffu;
const uint v107 = v106 + 0x1u;
const uint v108 = v107 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v108);
vm_st(vm_b, vm_o + 0ul, v95);
}
break;
} while (false);
do {
v114 = v113 + v102;
v115 = v88 & 0xffffu;
v116 = v103 + v115;
v119 = v37 & 0x7u;
const uint v120 = v37 & 0x6u;
const bool v121 = v120 == 0x4u;
v122 = v119 < 0x4u;
if (v121) {
do {
do {
const uint v123 = v88 & 0xffu;
const bool v124 = v123 == 0x0u;
if (!(v124)) {
break;
}
do {
v125 = v88 + 0xffffff40u;
const bool v126 = v125 > v88;
const uint v127 = uint(v126);
v128 = v90 - v127;
v129 = v125 >> 0x10u;
const uint v130 = v128 & 0xffu;
const uint v131 = v130 << 0x10u;
const uint v132 = v129 | v131;
v133 = min(v132, 0x1fffffu);
const uint v134 = v133 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v134);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v135_0 = as_type<float>(vm_v.x);
v135_1 = as_type<float>(vm_v.y);
v135_2 = as_type<float>(0u);
v135_3 = as_type<float>(0u);
v135_4 = 0u;
}
const float v136 = v135_0;
const float v137 = v135_1;
v138 = as_type<uint>(v136);
v139 = as_type<uint>(v137);
const bool v141 = v138 == 0x0u;
if (!(v141)) {
break;
}
const uint v142 = v133 % 0xfffu;
const uint v143 = v142 + 0x1u;
const uint v144 = v143 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v144);
vm_st(vm_b, vm_o + 0ul, v133);
}
break;
} while (false);
do {
v148 = v113 + v138;
const uint v149 = v125 & 0xffffu;
v150 = v139 + v149;
v151 = v125 + 0x4u;
const bool v152 = v151 < v125;
const uint v153 = uint(v152);
const uint v154 = v128 + v153;
const uint v157 = v151 >> 0x10u;
v158 = v129 != v157;
const uint v160 = v154 & 0xffu;
const uint v161 = v160 << 0x10u;
const uint v162 = v157 | v161;
v163 = min(v162, 0x1fffffu);
const uint v164 = v163 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v164);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v165_0 = as_type<float>(vm_v.x);
v165_1 = as_type<float>(vm_v.y);
v165_2 = as_type<float>(0u);
v165_3 = as_type<float>(0u);
v165_4 = 0u;
}
const float v166 = v165_0;
const float v167 = v165_1;
v168 = as_type<uint>(v166);
v169 = as_type<uint>(v167);
const bool v171 = v168 == 0x0u;
const bool v172 = v171 & v158;
if (!(v172)) {
break;
}
const uint v173 = v163 % 0xfffu;
const uint v174 = v173 + 0x1u;
const uint v175 = v174 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v175);
vm_st(vm_b, vm_o + 0ul, v163);
}
break;
} while (false);
const uint v179 = v113 + v168;
const uint v180 = v151 & 0xffffu;
const uint v181 = v169 + v180;
const uint v182 = v181 - 0x4u;
vm_d1 = vm_heap_buf(res, v148);
v185_0 = as_type<float>(vm_ld(vm_d1, ulong(v150)));
const float v186 = v185_0;
const uint v187 = as_type<uint>(v186);
v192 = select(v148, v179, v158);
const uint v193 = select(v150, v182, v158);
const uint v194 = v193 + 0x4u;
vm_d2 = vm_heap_buf(res, v192);
v197_0 = as_type<float>(vm_ld(vm_d2, ulong(v194)));
const float v198 = v197_0;
v199 = as_type<uint>(v198);
const bool v200 = v187 == 0x31545256u;
const bool v201 = v199 <= 0x8u;
const bool v202 = v200 & v201;
if (!(v202)) {
break;
}
const bool v203 = v199 != 0x0u;
if (v203) {
do {
do {
const bool v204 = v119 == 0x5u;
if (v204) {
v207 = v206 + v199;
const uint v211 = v41 - 0x1u;
const bool v212 = v211 < 0x7f800000u;
const float v213 = select(as_type<float>(0x00000000u), v40, v212);
{ raytracing::intersection_params vm_p; vm_p.assume_geometry_type(raytracing::geometry_type::triangle); vm_p.force_opacity(raytracing::forced_opacity::non_opaque); float3 vm_rdir = float3(v50, v52, v56); bool vm_rzero = ((as_type<uint>(vm_rdir.x) | as_type<uint>(vm_rdir.y) | as_type<uint>(vm_rdir.z)) & 0x7fffffffu) == 0u; vm_rq0.reset(raytracing::ray(float3(v42, v46, v48), vm_rzero ? float3(0.0f, 0.0f, 1.0f) : vm_rdir, as_type<float>(0x00000000u), v213), vm_heap_as(res, v207), vm_rzero ? 0u : ((0xffu) & 0xffu), vm_p); }
break;
} else {
v215 = v1_s;
const bool v216 = v215 > 0x3u;
if (v216) {
const float v217 = vm_rq0.get_candidate_triangle_distance();
const bool v218 = v40 <= v217;
if (!(v218)) {
break;
}
vm_rq0.commit_triangle_intersection();
break;
} else {
const bool v220 = v215 == 0x1u;
if (!(v220)) {
vm_j = 20u; break;
}
break;
}
}
} while (false);
if (vm_j != 0u) { if (vm_j == 20u) { vm_j = 0u; } break; }
const bool v221 = vm_rq0.next();
if (!(v221)) {
break;
}
v1_s = 0x1u;
v223 = vm_rq0.get_candidate_instance_id();
do {
const uint v225 = v223 * 0x80u;
const uint v226 = v225 + 0xb4u;
v227 = v88 + v226;
const bool v228 = v227 < v88;
const uint v229 = uint(v228);
const uint v230 = v90 + v229;
const uint v231 = v227 >> 0x10u;
const uint v232 = v230 & 0xffu;
const uint v233 = v232 << 0x10u;
const uint v234 = v231 | v233;
v235 = min(v234, 0x1fffffu);
const uint v236 = v235 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v236);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v237_0 = as_type<float>(vm_v.x);
v237_1 = as_type<float>(vm_v.y);
v237_2 = as_type<float>(0u);
v237_3 = as_type<float>(0u);
v237_4 = 0u;
}
const float v238 = v237_0;
const float v239 = v237_1;
v240 = as_type<uint>(v238);
v241 = as_type<uint>(v239);
const bool v243 = v240 == 0x0u;
if (!(v243)) {
break;
}
const uint v244 = v235 % 0xfffu;
const uint v245 = v244 + 0x1u;
const uint v246 = v245 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v246);
vm_st(vm_b, vm_o + 0ul, v235);
}
break;
} while (false);
v250 = v113 + v240;
const uint v251 = v227 & 0xffffu;
const uint v252 = v241 + v251;
vm_d3 = vm_heap_buf(res, v250);
v255_0 = as_type<float>(vm_ld(vm_d3, ulong(v252)));
const float v256 = v255_0;
const uint v257 = as_type<uint>(v256);
v5_s = v257;
const uint v259 = v223 << 0x4u;
const uint v260 = v259 + 0x36u;
v703 = v260;
v704 = 0x24u;
v705 = 0xffffffffu;
v706 = 0xffffffffu;
vm_j = 25u; break;
} while (false);
if (vm_j != 0u) { if (vm_j == 24u) { vm_j = 0u; } break; }
v1_s = 0x0u;
v703 = 0xffffffffu;
v704 = 0xffffffffu;
v705 = 0xffffffffu;
v706 = 0xffffffffu;
vm_j = 25u; break;
} else {
const uint v262 = v1_s;
const bool v263 = v262 == 0x1u;
if (v263) {
const uint v264 = v88 + 0x40u;
v1_s = v264;
v2_s = v90;
v703 = 0x28u;
v704 = 0xffffffffu;
v705 = 0xffffffffu;
v706 = 0xffffffffu;
vm_j = 25u; break;
} else {
v703 = 0xffffffffu;
v704 = 0xffffffffu;
v705 = 0xffffffffu;
v706 = 0xffffffffu;
vm_j = 25u; break;
}
}
} while (false);
if (vm_j != 0u) { if (vm_j == 25u) { vm_j = 0u; } break; }
do {
vm_d4 = vm_heap_buf(res, v114);
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v116);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v268_0 = as_type<float>(vm_v.x);
v268_1 = as_type<float>(vm_v.y);
v268_2 = as_type<float>(vm_v.z);
v268_3 = as_type<float>(vm_v.w);
v268_4 = 0u;
}
const float v269 = v268_0;
v270 = as_type<uint>(v269);
const float v271 = v268_1;
v272 = as_type<uint>(v271);
const float v273 = v268_2;
v274 = as_type<uint>(v273);
const float v275 = v268_3;
v276 = as_type<uint>(v275);
const bool v277 = v119 == 0x5u;
if (v277) {
do {
const uint v278 = v116 + 0x10u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v278);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v279_0 = as_type<float>(vm_v.x);
v279_1 = as_type<float>(vm_v.y);
v279_2 = as_type<float>(vm_v.z);
v279_3 = as_type<float>(vm_v.w);
v279_4 = 0u;
}
v280 = v279_0;
v282 = v279_1;
v284 = v279_2;
v286 = v279_3;
const uint v288 = v116 + 0x20u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v288);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v289_0 = as_type<float>(vm_v.x);
v289_1 = as_type<float>(vm_v.y);
v289_2 = as_type<float>(vm_v.z);
v289_3 = as_type<float>(vm_v.w);
v289_4 = 0u;
}
v290 = v289_0;
v292 = v289_1;
v294 = v289_2;
v296 = v289_3;
const uint v298 = v116 + 0x30u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v298);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v299_0 = as_type<float>(vm_v.x);
v299_1 = as_type<float>(vm_v.y);
v299_2 = as_type<float>(vm_v.z);
v299_3 = as_type<float>(vm_v.w);
v299_4 = 0u;
}
v300 = v299_0;
v302 = v299_1;
v304 = v299_2;
v306 = v299_3;
const bool v309 = v115 > 0xff80u;
if (v309) {
do {
v341 = v88 + 0x40u;
const bool v342 = v341 < v88;
const uint v343 = uint(v342);
const uint v344 = v90 + v343;
const uint v345 = v341 >> 0x10u;
const uint v346 = v344 & 0xffu;
const uint v347 = v346 << 0x10u;
const uint v348 = v345 | v347;
v349 = min(v348, 0x1fffffu);
const uint v350 = v349 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v350);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v351_0 = as_type<float>(vm_v.x);
v351_1 = as_type<float>(vm_v.y);
v351_2 = as_type<float>(0u);
v351_3 = as_type<float>(0u);
v351_4 = 0u;
}
const float v352 = v351_0;
const float v353 = v351_1;
v354 = as_type<uint>(v352);
v355 = as_type<uint>(v353);
v356 = v354 != 0x0u;
const bool v357 = v354 == 0x0u;
if (!(v357)) {
break;
}
const uint v358 = v349 % 0xfffu;
const uint v359 = v358 + 0x1u;
const uint v360 = v359 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v360);
vm_st(vm_b, vm_o + 0ul, v349);
}
break;
} while (false);
v364 = v113 + v354;
const uint v365 = v341 & 0xffffu;
const uint v366 = v355 + v365;
vm_d5 = vm_heap_buf(res, v364);
{
VBuf vm_b = vm_d5;
ulong vm_o = ulong(v366);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v370_0 = as_type<float>(vm_v.x);
v370_1 = as_type<float>(vm_v.y);
v370_2 = as_type<float>(vm_v.z);
v370_3 = as_type<float>(vm_v.w);
v370_4 = 0u;
}
const float v371 = v370_0;
const uint v372 = as_type<uint>(v371);
const float v373 = v370_1;
const uint v374 = as_type<uint>(v373);
const float v375 = v370_2;
const uint v376 = as_type<uint>(v375);
const float v377 = v370_3;
const uint v378 = as_type<uint>(v377);
const uint v379 = v366 + 0x10u;
{
VBuf vm_b = vm_d5;
ulong vm_o = ulong(v379);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v380_0 = as_type<float>(vm_v.x);
v380_1 = as_type<float>(vm_v.y);
v380_2 = as_type<float>(vm_v.z);
v380_3 = as_type<float>(vm_v.w);
v380_4 = 0u;
}
const float v381 = v380_0;
const uint v382 = as_type<uint>(v381);
const float v383 = v380_1;
const uint v384 = as_type<uint>(v383);
const float v385 = v380_2;
const uint v386 = as_type<uint>(v385);
const float v387 = v380_3;
const uint v388 = as_type<uint>(v387);
const uint v389 = v366 + 0x20u;
{
VBuf vm_b = vm_d5;
ulong vm_o = ulong(v389);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v390_0 = as_type<float>(vm_v.x);
v390_1 = as_type<float>(vm_v.y);
v390_2 = as_type<float>(vm_v.z);
v390_3 = as_type<float>(vm_v.w);
v390_4 = 0u;
}
const float v391 = v390_0;
const uint v392 = as_type<uint>(v391);
const float v393 = v390_1;
const uint v394 = as_type<uint>(v393);
const float v395 = v390_2;
const uint v396 = as_type<uint>(v395);
const float v397 = v390_3;
const uint v398 = as_type<uint>(v397);
v399 = v372;
v400 = v374;
v401 = v376;
v402 = v378;
v403 = v382;
v404 = v384;
v405 = v386;
v406 = v388;
v407 = v392;
v408 = v394;
v409 = v396;
v410 = v398;
v411 = v356;
break;
} else {
const uint v310 = v116 + 0x40u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v310);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v312_0 = as_type<float>(vm_v.x);
v312_1 = as_type<float>(vm_v.y);
v312_2 = as_type<float>(vm_v.z);
v312_3 = as_type<float>(vm_v.w);
v312_4 = 0u;
}
const float v313 = v312_0;
const uint v314 = as_type<uint>(v313);
const float v315 = v312_1;
const uint v316 = as_type<uint>(v315);
const float v317 = v312_2;
const uint v318 = as_type<uint>(v317);
const float v319 = v312_3;
const uint v320 = as_type<uint>(v319);
const uint v321 = v310 + 0x10u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v321);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v322_0 = as_type<float>(vm_v.x);
v322_1 = as_type<float>(vm_v.y);
v322_2 = as_type<float>(vm_v.z);
v322_3 = as_type<float>(vm_v.w);
v322_4 = 0u;
}
const float v323 = v322_0;
const uint v324 = as_type<uint>(v323);
const float v325 = v322_1;
const uint v326 = as_type<uint>(v325);
const float v327 = v322_2;
const uint v328 = as_type<uint>(v327);
const float v329 = v322_3;
const uint v330 = as_type<uint>(v329);
const uint v331 = v310 + 0x20u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v331);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v332_0 = as_type<float>(vm_v.x);
v332_1 = as_type<float>(vm_v.y);
v332_2 = as_type<float>(vm_v.z);
v332_3 = as_type<float>(vm_v.w);
v332_4 = 0u;
}
const float v333 = v332_0;
const uint v334 = as_type<uint>(v333);
const float v335 = v332_1;
const uint v336 = as_type<uint>(v335);
const float v337 = v332_2;
const uint v338 = as_type<uint>(v337);
const float v339 = v332_3;
const uint v340 = as_type<uint>(v339);
v399 = v314;
v400 = v316;
v401 = v318;
v402 = v320;
v403 = v324;
v404 = v326;
v405 = v328;
v406 = v330;
v407 = v334;
v408 = v336;
v409 = v338;
v410 = v340;
v411 = v104;
break;
}
} while (false);
const float v424 = as_type<float>(v399);
const float v425 = as_type<float>(v400);
const float v426 = as_type<float>(v401);
const float v427 = as_type<float>(v402);
const float v428 = as_type<float>(v403);
const float v429 = as_type<float>(v404);
const float v430 = as_type<float>(v405);
const float v431 = as_type<float>(v406);
const float v432 = as_type<float>(v407);
const float v433 = as_type<float>(v408);
const float v434 = as_type<float>(v409);
const float v435 = as_type<float>(v410);
v502 = v411;
v504 = v280;
v505 = v282;
v506 = v284;
v507 = v286;
v508 = v290;
v509 = v292;
v510 = v294;
v511 = v296;
v512 = v300;
v513 = v302;
v514 = v304;
v515 = v306;
v516 = v424;
v517 = v425;
v518 = v426;
v519 = v427;
v520 = v428;
v521 = v429;
v522 = v430;
v523 = v431;
v524 = v432;
v525 = v433;
v526 = v434;
v527 = v435;
break;
} else {
const uint v436 = v116 + 0x10u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v436);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v437_0 = as_type<float>(vm_v.x);
v437_1 = as_type<float>(vm_v.y);
v437_2 = as_type<float>(vm_v.z);
v437_3 = as_type<float>(vm_v.w);
v437_4 = 0u;
}
const float v438 = v437_0;
const uint v439 = as_type<uint>(v438);
const float v440 = v437_1;
const uint v441 = as_type<uint>(v440);
const float v442 = v437_2;
const uint v443 = as_type<uint>(v442);
const float v444 = v437_3;
const uint v445 = as_type<uint>(v444);
const uint v446 = v116 + 0x20u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v446);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v447_0 = as_type<float>(vm_v.x);
v447_1 = as_type<float>(vm_v.y);
v447_2 = as_type<float>(vm_v.z);
v447_3 = as_type<float>(vm_v.w);
v447_4 = 0u;
}
const float v448 = v447_0;
const uint v449 = as_type<uint>(v448);
const float v450 = v447_1;
const uint v451 = as_type<uint>(v450);
const float v452 = v447_2;
const uint v453 = as_type<uint>(v452);
const float v454 = v447_3;
const uint v455 = as_type<uint>(v454);
const uint v456 = v116 + 0x30u;
{
VBuf vm_b = vm_d4;
ulong vm_o = ulong(v456);
uint4 vm_v = vm_ld4(vm_b, vm_o);
v457_0 = as_type<float>(vm_v.x);
v457_1 = as_type<float>(vm_v.y);
v457_2 = as_type<float>(vm_v.z);
v457_3 = as_type<float>(vm_v.w);
v457_4 = 0u;
}
const float v458 = v457_0;
const uint v459 = as_type<uint>(v458);
const float v460 = v457_1;
const uint v461 = as_type<uint>(v460);
const float v462 = v457_2;
const uint v463 = as_type<uint>(v462);
const float v464 = v457_3;
const uint v465 = as_type<uint>(v464);
const float v466 = float(as_type<half>(ushort(v439)));
const uint v467 = v439 >> 0x10u;
const float v468 = float(as_type<half>(ushort(v467)));
const float v469 = float(as_type<half>(ushort(v441)));
const uint v470 = v441 >> 0x10u;
const float v471 = float(as_type<half>(ushort(v470)));
const float v472 = float(as_type<half>(ushort(v443)));
const uint v473 = v443 >> 0x10u;
const float v474 = float(as_type<half>(ushort(v473)));
const float v475 = float(as_type<half>(ushort(v445)));
const uint v476 = v445 >> 0x10u;
const float v477 = float(as_type<half>(ushort(v476)));
const float v478 = float(as_type<half>(ushort(v449)));
const uint v479 = v449 >> 0x10u;
const float v480 = float(as_type<half>(ushort(v479)));
const float v481 = float(as_type<half>(ushort(v451)));
const uint v482 = v451 >> 0x10u;
const float v483 = float(as_type<half>(ushort(v482)));
const float v484 = float(as_type<half>(ushort(v453)));
const uint v485 = v453 >> 0x10u;
const float v486 = float(as_type<half>(ushort(v485)));
const float v487 = float(as_type<half>(ushort(v455)));
const uint v488 = v455 >> 0x10u;
const float v489 = float(as_type<half>(ushort(v488)));
const float v490 = float(as_type<half>(ushort(v459)));
const uint v491 = v459 >> 0x10u;
const float v492 = float(as_type<half>(ushort(v491)));
const float v493 = float(as_type<half>(ushort(v461)));
const uint v494 = v461 >> 0x10u;
const float v495 = float(as_type<half>(ushort(v494)));
const float v496 = float(as_type<half>(ushort(v463)));
const uint v497 = v463 >> 0x10u;
const float v498 = float(as_type<half>(ushort(v497)));
const float v499 = float(as_type<half>(ushort(v465)));
const uint v500 = v465 >> 0x10u;
const float v501 = float(as_type<half>(ushort(v500)));
v502 = v104;
v504 = v466;
v505 = v468;
v506 = v469;
v507 = v471;
v508 = v472;
v509 = v474;
v510 = v475;
v511 = v477;
v512 = v478;
v513 = v480;
v514 = v481;
v515 = v483;
v516 = v484;
v517 = v486;
v518 = v487;
v519 = v489;
v520 = v490;
v521 = v492;
v522 = v493;
v523 = v495;
v524 = v496;
v525 = v498;
v526 = v499;
v527 = v501;
break;
}
} while (false);
const bool v503 = v104 & v502;
const float v528 = fast::fmax(v58, as_type<float>(0xff7fffffu));
const float v529 = fast::fmin(v528, as_type<float>(0x7f7fffffu));
const float v530 = fast::fmax(v60, as_type<float>(0xff7fffffu));
const float v531 = fast::fmin(v530, as_type<float>(0x7f7fffffu));
const float v532 = fast::fmax(v62, as_type<float>(0xff7fffffu));
const float v533 = fast::fmin(v532, as_type<float>(0x7f7fffffu));
const float v534 = v504 - v42;
const float v535 = v534 * v529;
const float v536 = v507 - v42;
const float v537 = v536 * v529;
const float v538 = fast::fmin(v535, v537);
const float v539 = fast::fmax(v535, v537);
const float v540 = v505 - v46;
const float v541 = v540 * v531;
const float v542 = v508 - v46;
const float v543 = v542 * v531;
const float v544 = fast::fmin(v541, v543);
const float v545 = fast::fmax(v541, v543);
const float v546 = v506 - v48;
const float v547 = v546 * v533;
const float v548 = v509 - v48;
const float v549 = v548 * v533;
const float v550 = fast::fmin(v547, v549);
const float v551 = fast::fmax(v547, v549);
const float v552 = fast::fmax(v538, v544);
const float v553 = fast::fmax(v552, v550);
const float v554 = fast::fmin(v539, v545);
const float v555 = fast::fmin(v554, v551);
const float v556 = fast::fmax(v553, as_type<float>(0x00000000u));
const bool v557 = v555 >= v556;
const bool v558 = v553 < v40;
const uint v559 = as_type<uint>(v504);
const uint v560 = v559 & 0x7fffffffu;
const bool v561 = v560 > 0x7f800000u;
const bool v562 = v561 != true;
const bool v565 = v270 != 0xffffffffu;
const bool v1104 = v104 & v557;
const bool v1105 = v1104 & v558;
const bool v1106 = v1105 & v562;
const bool v1107 = v1106 & v565;
const uint v568 = select(0xffffffffu, v270, v1107);
const float v569 = select(as_type<float>(0x7f800000u), v553, v1107);
const float v570 = v510 - v42;
const float v571 = v570 * v529;
const float v572 = v513 - v42;
const float v573 = v572 * v529;
const float v574 = fast::fmin(v571, v573);
const float v575 = fast::fmax(v571, v573);
const float v576 = v511 - v46;
const float v577 = v576 * v531;
const float v578 = v514 - v46;
const float v579 = v578 * v531;
const float v580 = fast::fmin(v577, v579);
const float v581 = fast::fmax(v577, v579);
const float v582 = v512 - v48;
const float v583 = v582 * v533;
const float v584 = v515 - v48;
const float v585 = v584 * v533;
const float v586 = fast::fmin(v583, v585);
const float v587 = fast::fmax(v583, v585);
const float v588 = fast::fmax(v574, v580);
const float v589 = fast::fmax(v588, v586);
const float v590 = fast::fmin(v575, v581);
const float v591 = fast::fmin(v590, v587);
const float v592 = fast::fmax(v589, as_type<float>(0x00000000u));
const bool v593 = v591 >= v592;
const bool v594 = v589 < v40;
const uint v595 = as_type<uint>(v510);
const uint v596 = v595 & 0x7fffffffu;
const bool v597 = v596 > 0x7f800000u;
const bool v598 = v597 != true;
const bool v601 = v272 != 0xffffffffu;
const bool v1108 = v104 & v593;
const bool v1109 = v1108 & v594;
const bool v1110 = v1109 & v598;
const bool v1111 = v1110 & v601;
const uint v604 = select(0xffffffffu, v272, v1111);
const float v605 = select(as_type<float>(0x7f800000u), v589, v1111);
const float v606 = v516 - v42;
const float v607 = v606 * v529;
const float v608 = v519 - v42;
const float v609 = v608 * v529;
const float v610 = fast::fmin(v607, v609);
const float v611 = fast::fmax(v607, v609);
const float v612 = v517 - v46;
const float v613 = v612 * v531;
const float v614 = v520 - v46;
const float v615 = v614 * v531;
const float v616 = fast::fmin(v613, v615);
const float v617 = fast::fmax(v613, v615);
const float v618 = v518 - v48;
const float v619 = v618 * v533;
const float v620 = v521 - v48;
const float v621 = v620 * v533;
const float v622 = fast::fmin(v619, v621);
const float v623 = fast::fmax(v619, v621);
const float v624 = fast::fmax(v610, v616);
const float v625 = fast::fmax(v624, v622);
const float v626 = fast::fmin(v611, v617);
const float v627 = fast::fmin(v626, v623);
const float v628 = fast::fmax(v625, as_type<float>(0x00000000u));
const bool v629 = v627 >= v628;
const bool v630 = v625 < v40;
const uint v631 = as_type<uint>(v516);
const uint v632 = v631 & 0x7fffffffu;
const bool v633 = v632 > 0x7f800000u;
const bool v634 = v633 != true;
const bool v637 = v274 != 0xffffffffu;
const bool v1113 = v503 & v629;
const bool v1114 = v1113 & v630;
const bool v1115 = v1114 & v634;
const bool v1116 = v1115 & v637;
const uint v640 = select(0xffffffffu, v274, v1116);
const float v641 = select(as_type<float>(0x7f800000u), v625, v1116);
const float v642 = v522 - v42;
const float v643 = v642 * v529;
const float v644 = v525 - v42;
const float v645 = v644 * v529;
const float v646 = fast::fmin(v643, v645);
const float v647 = fast::fmax(v643, v645);
const float v648 = v523 - v46;
const float v649 = v648 * v531;
const float v650 = v526 - v46;
const float v651 = v650 * v531;
const float v652 = fast::fmin(v649, v651);
const float v653 = fast::fmax(v649, v651);
const float v654 = v524 - v48;
const float v655 = v654 * v533;
const float v656 = v527 - v48;
const float v657 = v656 * v533;
const float v658 = fast::fmin(v655, v657);
const float v659 = fast::fmax(v655, v657);
const float v660 = fast::fmax(v646, v652);
const float v661 = fast::fmax(v660, v658);
const float v662 = fast::fmin(v647, v653);
const float v663 = fast::fmin(v662, v659);
const float v664 = fast::fmax(v661, as_type<float>(0x00000000u));
const bool v665 = v663 >= v664;
const bool v666 = v661 < v40;
const uint v667 = as_type<uint>(v522);
const uint v668 = v667 & 0x7fffffffu;
const bool v669 = v668 > 0x7f800000u;
const bool v670 = v669 != true;
const bool v673 = v276 != 0xffffffffu;
const bool v1118 = v503 & v665;
const bool v1119 = v1118 & v666;
const bool v1120 = v1119 & v670;
const bool v1121 = v1120 & v673;
const uint v676 = select(0xffffffffu, v276, v1121);
const float v677 = select(as_type<float>(0x7f800000u), v661, v1121);
const bool v678 = v605 < v569;
const float v679 = select(v569, v605, v678);
const float v680 = select(v605, v569, v678);
const uint v681 = select(v568, v604, v678);
const uint v682 = select(v604, v568, v678);
const bool v683 = v677 < v641;
const float v684 = select(v641, v677, v683);
const float v685 = select(v677, v641, v683);
const uint v686 = select(v640, v676, v683);
const uint v687 = select(v676, v640, v683);
const bool v688 = v684 < v679;
const float v690 = select(v684, v679, v688);
const uint v691 = select(v681, v686, v688);
const uint v692 = select(v686, v681, v688);
const bool v693 = v685 < v680;
const float v694 = select(v680, v685, v693);
const uint v696 = select(v682, v687, v693);
const uint v697 = select(v687, v682, v693);
const bool v698 = v690 < v694;
const uint v701 = select(v696, v692, v698);
const uint v702 = select(v692, v696, v698);
v703 = v691;
v704 = v701;
v705 = v702;
v706 = v697;
break;
} while (false);
if (vm_j != 0u) { if (vm_j == 7u) { vm_j = 0u; } break; }
v918 = v703;
v919 = v704;
v920 = v705;
v921 = v706;
break;
} else {
if (!(v122)) {
v918 = 0x7f800000u;
v919 = 0x3f800000u;
v920 = 0x0u;
v921 = 0x0u;
break;
}
do {
const uint v707 = v1_s;
const uint v708 = v2_s;
const bool v709 = v707 > 0x3u;
const bool v710 = v707 == v88;
const bool v711 = v708 == v90;
v712 = v119 == 0x0u;
const bool v713 = v709 & v710;
const bool v714 = v713 & v711;
const bool v715 = v714 & v712;
if (v715) {
const float v716 = vm_rq0.get_candidate_triangle_distance();
const bool v717 = vm_rq0.is_candidate_triangle_front_facing();
const float v718 = vm_rq0.get_candidate_triangle_barycentric_coord()[0];
const float v719 = vm_rq0.get_candidate_triangle_barycentric_coord()[1];
const uint v720 = v5_s;
const uint v721 = v720 & 0x2000000u;
const bool v722 = v721 != 0x0u;
const bool v723 = v717 != v722;
const float v724 = select(as_type<float>(0xbf800000u), as_type<float>(0x3f800000u), v723);
const float v725 = v716 * v724;
const float v726 = v718 * v724;
const float v727 = v719 * v724;
const uint v728 = as_type<uint>(v725);
const uint v729 = as_type<uint>(v724);
const uint v730 = as_type<uint>(v726);
const uint v731 = as_type<uint>(v727);
v914 = v728;
v915 = v729;
v916 = v730;
v917 = v731;
break;
} else {
const uint v732 = v116 + 0x3cu;
vm_d6 = vm_heap_buf(res, v114);
v733_0 = as_type<float>(vm_ld(vm_d6, ulong(v732)));
const float v734 = v733_0;
const uint v735 = as_type<uint>(v734);
const uint v736 = v119 << 0x3u;
const uint v737 = v735 >> v736;
const uint v738 = v737 & 0x3u;
const uint v739 = v737 >> 0x2u;
const uint v740 = v739 & 0x3u;
const uint v741 = 0x3u - v738;
const uint v742 = v741 - v740;
const uint v743 = v742 & 0x3u;
const bool v745 = v119 == 0x1u;
const bool v746 = v119 == 0x2u;
const uint v747 = select(0x42u, 0x432u, v746);
const uint v748 = select(v747, 0x231u, v745);
const uint v749 = select(v748, 0x210u, v712);
const uint v750 = v743 << 0x2u;
const uint v751 = v749 >> v750;
const uint v752 = v751 & 0xfu;
const uint v753 = v752 * 0xcu;
const uint v754 = v116 + v753;
{
VBuf vm_b = vm_d6;
ulong vm_o = ulong(v754);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v756_0 = as_type<float>(vm_v.x);
v756_1 = as_type<float>(vm_v.y);
v756_2 = as_type<float>(vm_ld(vm_b, vm_o + 8ul));
v756_3 = as_type<float>(0u);
v756_4 = 0u;
}
const float v757 = v756_0;
const float v759 = v756_1;
const float v761 = v756_2;
const float v764 = v757 - v42;
const float v766 = v759 - v46;
const float v768 = v761 - v48;
const uint v769 = v738 << 0x2u;
const uint v770 = v749 >> v769;
const uint v771 = v770 & 0xfu;
const uint v772 = v771 * 0xcu;
const uint v773 = v116 + v772;
{
VBuf vm_b = vm_d6;
ulong vm_o = ulong(v773);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v775_0 = as_type<float>(vm_v.x);
v775_1 = as_type<float>(vm_v.y);
v775_2 = as_type<float>(vm_ld(vm_b, vm_o + 8ul));
v775_3 = as_type<float>(0u);
v775_4 = 0u;
}
const float v776 = v775_0;
const float v778 = v775_1;
const float v780 = v775_2;
const float v783 = v776 - v42;
const float v785 = v778 - v46;
const float v787 = v780 - v48;
const uint v788 = v740 << 0x2u;
const uint v789 = v749 >> v788;
const uint v790 = v789 & 0xfu;
const uint v791 = v790 * 0xcu;
const uint v792 = v116 + v791;
{
VBuf vm_b = vm_d6;
ulong vm_o = ulong(v792);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v794_0 = as_type<float>(vm_v.x);
v794_1 = as_type<float>(vm_v.y);
v794_2 = as_type<float>(vm_ld(vm_b, vm_o + 8ul));
v794_3 = as_type<float>(0u);
v794_4 = 0u;
}
const float v795 = v794_0;
const float v797 = v794_1;
const float v799 = v794_2;
const float v802 = v795 - v42;
const float v804 = v797 - v46;
const float v806 = v799 - v48;
const float v807 = fast::fabs(v50);
const float v808 = fast::fabs(v52);
const float v809 = fast::fabs(v56);
const bool v810 = v807 >= v808;
const bool v811 = v807 >= v809;
const bool v812 = v808 >= v809;
const bool v813 = v810 & v811;
const bool v814 = v810 != true;
const bool v815 = v814 & v812;
const float v816 = select(v56, v52, v815);
const float v817 = select(v816, v50, v813);
const bool v818 = v817 < as_type<float>(0x00000000u);
const float v819 = select(v50, v56, v815);
const float v820 = select(v819, v52, v813);
const float v821 = select(v52, v50, v815);
const float v822 = select(v821, v56, v813);
const float v823 = select(v820, v822, v818);
const float v824 = select(v822, v820, v818);
const float v827 = select(v62, v60, v815);
const float v828 = select(v827, v58, v813);
const float v829 = v823 * v828;
const float v830 = v824 * v828;
const float v831 = select(v764, v768, v815);
const float v832 = select(v831, v766, v813);
const float v833 = select(v766, v764, v815);
const float v834 = select(v833, v768, v813);
const float v835 = select(v832, v834, v818);
const float v836 = select(v834, v832, v818);
const float v837 = select(v768, v766, v815);
const float v838 = select(v837, v764, v813);
const float v839 = v829 * v838;
const float v840 = v835 - v839;
const float v841 = v830 * v838;
const float v842 = v836 - v841;
const float v843 = v828 * v838;
const float v844 = select(v783, v787, v815);
const float v845 = select(v844, v785, v813);
const float v846 = select(v785, v783, v815);
const float v847 = select(v846, v787, v813);
const float v848 = select(v845, v847, v818);
const float v849 = select(v847, v845, v818);
const float v850 = select(v787, v785, v815);
const float v851 = select(v850, v783, v813);
const float v852 = v829 * v851;
const float v853 = v848 - v852;
const float v854 = v830 * v851;
const float v855 = v849 - v854;
const float v856 = v828 * v851;
const float v857 = select(v802, v806, v815);
const float v858 = select(v857, v804, v813);
const float v859 = select(v804, v802, v815);
const float v860 = select(v859, v806, v813);
const float v861 = select(v858, v860, v818);
const float v862 = select(v860, v858, v818);
const float v863 = select(v806, v804, v815);
const float v864 = select(v863, v802, v813);
const float v865 = v829 * v864;
const float v866 = v861 - v865;
const float v867 = v830 * v864;
const float v868 = v862 - v867;
const float v869 = v828 * v864;
const float v870 = v866 * v855;
const float v871 = v868 * v853;
const float v872 = v870 - v871;
const float v873 = v840 * v868;
const float v874 = v842 * v866;
const float v875 = v873 - v874;
const float v876 = v853 * v842;
const float v877 = v855 * v840;
const float v878 = v876 - v877;
const bool v879 = v872 < as_type<float>(0x00000000u);
const bool v880 = v875 < as_type<float>(0x00000000u);
const bool v881 = v878 < as_type<float>(0x00000000u);
const bool v882 = v879 | v880;
const bool v883 = v882 | v881;
const bool v884 = v872 > as_type<float>(0x00000000u);
const bool v885 = v875 > as_type<float>(0x00000000u);
const bool v886 = v878 > as_type<float>(0x00000000u);
const bool v887 = v884 | v885;
const bool v888 = v887 | v886;
const bool v889 = v883 & v888;
const bool v890 = v889 != true;
const float v891 = v875 + v878;
const float v892 = v872 + v891;
const float v893 = v872 * v843;
const float v894 = v875 * v856;
const float v895 = v893 + v894;
const float v896 = v878 * v869;
const float v897 = v895 + v896;
const bool v898 = v892 > as_type<float>(0x00000000u);
const bool v899 = v897 >= as_type<float>(0x00000000u);
const bool v900 = v898 & v899;
const bool v901 = v892 < as_type<float>(0x00000000u);
const bool v902 = v897 <= as_type<float>(0x00000000u);
const bool v903 = v901 & v902;
const bool v904 = v900 | v903;
const bool v905 = v890 & v904;
const float v906 = select(as_type<float>(0x7f800000u), v897, v905);
const uint v907 = as_type<uint>(v906);
const float v908 = select(as_type<float>(0x3f800000u), v892, v905);
const uint v909 = as_type<uint>(v908);
const float v910 = select(as_type<float>(0x00000000u), v875, v905);
const uint v911 = as_type<uint>(v910);
const float v912 = select(as_type<float>(0x00000000u), v878, v905);
const uint v913 = as_type<uint>(v912);
v914 = v907;
v915 = v909;
v916 = v911;
v917 = v913;
break;
}
} while (false);
v918 = v914;
v919 = v915;
v920 = v916;
v921 = v917;
break;
}
} while (false);
do {
v922 = v918 + 0x30u;
const bool v923 = v922 < v918;
const uint v924 = uint(v923);
v925 = v919 + v924;
v926 = v922 >> 0x10u;
const uint v927 = v925 & 0xffu;
const uint v928 = v927 << 0x10u;
const uint v929 = v926 | v928;
v930 = min(v929, 0x1fffffu);
const bool v931 = v930 == v95;
const bool v932 = v931 & v104;
if (v932) {
v948 = v114;
v949 = v103;
break;
}
do {
const uint v933 = v930 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v933);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v934_0 = as_type<float>(vm_v.x);
v934_1 = as_type<float>(vm_v.y);
v934_2 = as_type<float>(0u);
v934_3 = as_type<float>(0u);
v934_4 = 0u;
}
const float v935 = v934_0;
const float v936 = v934_1;
v937 = as_type<uint>(v935);
v938 = as_type<uint>(v936);
const bool v940 = v937 == 0x0u;
if (!(v940)) {
break;
}
const uint v941 = v930 % 0xfffu;
const uint v942 = v941 + 0x1u;
const uint v943 = v942 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v943);
vm_st(vm_b, vm_o + 0ul, v930);
}
break;
} while (false);
const uint v947 = v113 + v937;
v948 = v947;
v949 = v938;
break;
} while (false);
do {
const uint v951 = v922 & 0xffffu;
v952 = v949 + v951;
v953 = v922 + 0xcu;
const bool v954 = v953 < v922;
const uint v955 = uint(v954);
const uint v956 = v925 + v955;
const uint v959 = v953 >> 0x10u;
v960 = v926 != v959;
const uint v962 = v956 & 0xffu;
const uint v963 = v962 << 0x10u;
const uint v964 = v959 | v963;
v965 = min(v964, 0x1fffffu);
const uint v966 = v965 << 0x3u;
{
VBuf vm_b = VM_SRV_254;
ulong vm_o = ulong(v966);
uint2 vm_v = vm_ld2(vm_b, vm_o);
v967_0 = as_type<float>(vm_v.x);
v967_1 = as_type<float>(vm_v.y);
v967_2 = as_type<float>(0u);
v967_3 = as_type<float>(0u);
v967_4 = 0u;
}
const float v968 = v967_0;
const float v969 = v967_1;
v970 = as_type<uint>(v968);
v971 = as_type<uint>(v969);
const bool v973 = v970 == 0x0u;
const bool v974 = v973 & v960;
if (!(v974)) {
break;
}
const uint v975 = v965 % 0xfffu;
const uint v976 = v975 + 0x1u;
const uint v977 = v976 << 0x2u;
{
VBuf vm_b = VM_UAV_253;
ulong vm_o = ulong(v977);
vm_st(vm_b, vm_o + 0ul, v965);
}
break;
} while (false);
do {
const uint v981 = v113 + v970;
const uint v982 = v953 & 0xffffu;
const uint v983 = v971 + v982;
const uint v984 = v983 - 0xcu;
vm_d7 = vm_heap_buf(res, v948);
v987_0 = as_type<float>(vm_ld(vm_d7, ulong(v952)));
const float v988 = v987_0;
v989 = as_type<uint>(v988);
const uint v990 = v922 + 0x4u;
const uint v992 = v990 >> 0x10u;
const bool v993 = v926 != v992;
v994 = select(v948, v981, v993);
const uint v995 = select(v952, v984, v993);
const uint v996 = v995 + 0x4u;
vm_d8 = vm_heap_buf(res, v994);
v999_0 = as_type<float>(vm_ld(vm_d8, ulong(v996)));
const float v1000 = v999_0;
v1001 = as_type<uint>(v1000);
const uint v1002 = v922 + 0x8u;
const uint v1004 = v1002 >> 0x10u;
const bool v1005 = v926 != v1004;
v1006 = select(v948, v981, v1005);
const uint v1007 = select(v952, v984, v1005);
const uint v1008 = v1007 + 0x8u;
vm_d9 = vm_heap_buf(res, v1006);
v1011_0 = as_type<float>(vm_ld(vm_d9, ulong(v1008)));
const float v1012 = v1011_0;
v1013 = as_type<uint>(v1012);
v1018 = select(v948, v981, v960);
const uint v1019 = select(v952, v984, v960);
const uint v1020 = v1019 + 0xcu;
vm_d10 = vm_heap_buf(res, v1018);
v1023_0 = as_type<float>(vm_ld(vm_d10, ulong(v1020)));
const float v1024 = v1023_0;
v1025 = as_type<uint>(v1024);
const uint v1026 = v1_s;
const uint v1027 = v2_s;
const bool v1028 = v1026 > 0x3u;
v1029 = v922 - v1026;
const uint v1030 = v1029 + 0xfu;
const bool v1031 = v1030 < 0x4fu;
const bool v1032 = v925 == v1027;
const bool v1033 = v1028 & v1031;
const bool v1034 = v1033 & v1032;
if (!(v1034)) {
v1087 = v989;
v1088 = v1001;
v1089 = v1013;
v1090 = v1025;
break;
}
const uint v1035 = vm_rq0.get_candidate_geometry_id();
const uint v1036 = vm_rq0.get_candidate_primitive_id();
const uint v1037 = v1035 << 0x8u;
const bool v1040 = v1029 < 0x40u;
const uint v1041 = v1029 >> 0x2u;
const bool v1042 = v1041 == 0xcu;
const uint v1043 = select(0x0u, v1037, v1042);
const bool v1044 = v1041 == 0xdu;
const uint v1045 = select(v1043, v1036, v1044);
const bool v1046 = v1041 == 0xeu;
const uint v1047 = select(v1045, 0xffffffffu, v1046);
const bool v1048 = v1041 == 0xfu;
const uint v1049 = select(v1047, 0x89u, v1048);
const uint v1050 = select(v989, v1049, v1040);
const uint v1051 = v1029 + 0x4u;
const bool v1052 = v1051 < 0x40u;
const uint v1053 = v1051 >> 0x2u;
const bool v1054 = v1053 == 0xcu;
const uint v1055 = select(0x0u, v1037, v1054);
const bool v1056 = v1053 == 0xdu;
const uint v1057 = select(v1055, v1036, v1056);
const bool v1058 = v1053 == 0xeu;
const uint v1059 = select(v1057, 0xffffffffu, v1058);
const bool v1060 = v1053 == 0xfu;
const uint v1061 = select(v1059, 0x89u, v1060);
const uint v1062 = select(v1001, v1061, v1052);
const uint v1063 = v1029 + 0x8u;
const bool v1064 = v1063 < 0x40u;
const uint v1065 = v1063 >> 0x2u;
const bool v1066 = v1065 == 0xcu;
const uint v1067 = select(0x0u, v1037, v1066);
const bool v1068 = v1065 == 0xdu;
const uint v1069 = select(v1067, v1036, v1068);
const bool v1070 = v1065 == 0xeu;
const uint v1071 = select(v1069, 0xffffffffu, v1070);
const bool v1072 = v1065 == 0xfu;
const uint v1073 = select(v1071, 0x89u, v1072);
const uint v1074 = select(v1013, v1073, v1064);
const uint v1075 = v1029 + 0xcu;
const bool v1076 = v1075 < 0x40u;
const uint v1077 = v1075 >> 0x2u;
const bool v1078 = v1077 == 0xcu;
const uint v1079 = select(0x0u, v1037, v1078);
const bool v1080 = v1077 == 0xdu;
const uint v1081 = select(v1079, v1036, v1080);
const bool v1082 = v1077 == 0xeu;
const uint v1083 = select(v1081, 0xffffffffu, v1082);
const bool v1084 = v1077 == 0xfu;
const uint v1085 = select(v1083, 0x89u, v1084);
const uint v1086 = select(v1025, v1085, v1076);
v1087 = v1050;
v1088 = v1062;
v1089 = v1074;
v1090 = v1086;
break;
} while (false);
const uint v1092 = v7 << 0x5u;
vm_d11 = vm_heap_buf(res, v26);
{
VBuf vm_b = vm_d11;
ulong vm_o = ulong(v1092);
vm_st4(vm_b, vm_o, uint4(v918, v919, v920, v921));
}
const uint v1102 = 0x10u + v1092;
{
VBuf vm_b = vm_d11;
ulong vm_o = ulong(v1102);
vm_st4(vm_b, vm_o, uint4(v1087, v1088, v1089, v1090));
}
return;
}
