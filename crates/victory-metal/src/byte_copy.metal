#include <metal_stdlib>
using namespace metal;

// Shared with byte_copy.rs (`Pass::params`, `BYTES_PER_THREAD`).
struct ByteCopy {
    uint src_skip, dst_skip, len, unused;
};

constant uint BYTES_PER_THREAD = 16;

// Copies `len` bytes from `src + src_skip` to `dst + dst_skip`, at any
// alignment. The ranges must not overlap: an overlapping copy goes through
// a scratch buffer in two passes.
kernel void copy_bytes(device const uchar *src [[buffer(0)]],
                       device uchar *dst [[buffer(1)]],
                       constant ByteCopy &copy [[buffer(2)]],
                       uint2 at [[thread_position_in_grid]],
                       uint2 grid [[threads_per_grid]]) {
    uint first = (at.y * grid.x + at.x) * BYTES_PER_THREAD;
    if (first >= copy.len) return;
    uint last = min(first + BYTES_PER_THREAD, copy.len);
    for (uint i = first; i < last; ++i) {
        dst[copy.dst_skip + i] = src[copy.src_skip + i];
    }
}
