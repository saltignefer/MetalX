// == threads [8, 4, 2] ==
#include <metal_stdlib>
#if __METAL_VERSION__ < 320
#error "math_mode(safe) needs MSL 3.2"
#endif
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;
// (prelude, constant tables and defines left out)
[[max_total_threads_per_threadgroup(64)]]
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
    uint vm_j = 0u;
    (void)vm_j;
const uint v0 = vm_tid.x;
{
VBuf vm_b = VM_UAV_2;
ulong vm_o = ulong(v0);
vm_st(vm_b, vm_o + 0ul, v0);
}
return;
}
// == threads [1, 1, 1] ==
#include <metal_stdlib>
#if __METAL_VERSION__ < 320
#error "math_mode(safe) needs MSL 3.2"
#endif
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;
// (prelude, constant tables and defines left out)
[[max_total_threads_per_threadgroup(1)]]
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
    uint vm_j = 0u;
    (void)vm_j;
const uint v0 = vm_tid.x;
{
VBuf vm_b = VM_UAV_2;
ulong vm_o = ulong(v0);
vm_st(vm_b, vm_o + 0ul, v0);
}
return;
}
// == threads [64, 1, 1] ==
#include <metal_stdlib>
#if __METAL_VERSION__ < 320
#error "math_mode(safe) needs MSL 3.2"
#endif
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;
// (prelude, constant tables and defines left out)
[[max_total_threads_per_threadgroup(64)]]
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
    uint vm_j = 0u;
    (void)vm_j;
const uint v0 = vm_tid.x;
{
VBuf vm_b = VM_UAV_2;
ulong vm_o = ulong(v0);
vm_st(vm_b, vm_o + 0ul, v0);
}
return;
}
// == threads [16, 16, 0] ==
#include <metal_stdlib>
#if __METAL_VERSION__ < 320
#error "math_mode(safe) needs MSL 3.2"
#endif
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;
// (prelude, constant tables and defines left out)
[[max_total_threads_per_threadgroup(256)]]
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
    uint vm_j = 0u;
    (void)vm_j;
const uint v0 = vm_tid.x;
{
VBuf vm_b = VM_UAV_2;
ulong vm_o = ulong(v0);
vm_st(vm_b, vm_o + 0ul, v0);
}
return;
}
