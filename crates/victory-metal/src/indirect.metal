#include <metal_stdlib>
using namespace metal;

struct Options {
    uint kind, words, stride, max_count, has_count, index_capacity, object_stride;
    uint draw_info[6];
    uint max_axis, max_groups, wide_x, count_work;
};

struct Record {
    uint args[5];
    uint padding;
    uint draw_info[6];
    uint grid[3];
    uint tail;
};

kernel void translate_indirect(device const uint *src [[buffer(0)]],
                               device const uint *count [[buffer(1)]],
                               device Record *dst [[buffer(2)]],
                               constant Options &opts [[buffer(3)]],
                               device atomic_uint *clamps [[buffer(4)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= opts.max_count) return;
    Record result = {};
    bool clamped = false;
    uint live = opts.has_count ? min(opts.max_count, *count) : opts.max_count;
    if (id < live) {
        device const uint *args = src + ulong(id) * opts.stride;
        for (uint i = 0; i < opts.words; ++i) result.args[i] = args[i];
        // A mesh record as the title wrote it: `(x, 0, 0)` with x > 0 in
        // `clamps[18]` (Metal launches no group for it, a direct DispatchMeshX
        // draws `(x, 1, 1)`), y or z past 1 in `clamps[19]`. Bit 4 of count_work
        // (`VICTORY_METAL_MESH_ZERO_AXIS`) runs a zero y or z as 1, keeping the other.
        if (opts.kind == 3u) {
            bool zero_axis = result.args[0] > 0u && (result.args[1] == 0u || result.args[2] == 0u);
            if ((opts.count_work & 1u) != 0u) {
                if (zero_axis) atomic_fetch_add_explicit(clamps + 18, 1u, memory_order_relaxed);
                if (result.args[1] > 1u || result.args[2] > 1u) atomic_fetch_add_explicit(clamps + 19, 1u, memory_order_relaxed);
            }
            if (zero_axis && (opts.count_work & 16u) != 0u) {
                result.args[1] = max(result.args[1], 1u);
                result.args[2] = max(result.args[2], 1u);
            }
        }
        if (opts.max_groups != 0) {
            uint3 original = uint3(result.args[0], result.args[1], result.args[2]);
            uint3 grid = min(original, uint3(opts.max_axis));
            // A dispatch's x up to wide_x runs as asked (`dispatch_wide_x`).
            if (original.x <= opts.wide_x) grid.x = original.x;
            if (all(grid != 0u)) {
                // Rust passes the dispatch or mesh ceiling in max_groups.
                // Divide the budget to avoid overflowing on untrusted axes.
                uint remaining = opts.max_groups;
                for (uint axis = 0; axis < 3; ++axis) {
                    grid[axis] = min(grid[axis], remaining);
                    remaining /= grid[axis];
                }
            }
            if (any(grid != original)) {
                if (any(grid == 0u)) grid = uint3(0);
                clamped = true;
                atomic_fetch_add_explicit(clamps, 1u, memory_order_relaxed);
                // Bit 3 tags a record `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE`
                // could dispatch untranslated: one it would run differently.
                if ((opts.count_work & 8u) != 0u) atomic_fetch_add_explicit(clamps + 13, 1u, memory_order_relaxed);
            }
            for (uint axis = 0; axis < 3; ++axis) result.args[axis] = grid[axis];
        }
    }
    // Console quad lists (kinds 6, 8) and quad strips (7, 9), indexed (6, 7)
    // or not (8, 9), draw a list the CPU expanded from the start of the index
    // view or from vertex 0: `per` source indices become six. A record is
    // rewritten into that list; a first index between two quads has no place
    // in it and draws nothing (counted as clamped). Vertex records move their
    // first instance to the indexed slot and draw with base vertex 0.
    if (opts.kind >= 6u && opts.kind <= 9u) {
        bool strip = (opts.kind & 1u) != 0u;
        uint per = strip ? 2u : 4u;
        uint count = result.args[0];
        uint first = result.args[2];
        uint units = strip ? (count >= 4u ? count / 2u - 1u : 0u) : count / 4u;
        if (first % per != 0u) {
            if (units != 0u && result.args[1] != 0u) atomic_fetch_add_explicit(clamps, 1u, memory_order_relaxed);
            units = 0u;
        }
        if (opts.kind >= 8u) {
            result.args[4] = result.args[3];
            result.args[3] = 0u;
        }
        // Bounded by the list before the multiply: garbage cannot wrap.
        uint quads = opts.index_capacity / 6u;
        result.args[0] = min(units, quads) * 6u;
        result.args[2] = min(first / per, quads) * 6u;
    }
    if (opts.kind == 1 || opts.kind >= 5) {
        uint first = result.args[2];
        result.args[0] = first < opts.index_capacity ? min(result.args[0], opts.index_capacity - first) : 0;
    }
    // A plain draw record past 2^20 instances or 2^26 vertices times instances
    // draws nothing (counted as clamped): garbage that would hang the GPU.
    // `clamps[16..=17]` keep the largest instances and product (after the
    // index-capacity trim and quad expansion above),
    // `clamps[20]` the records dropped.
    if (opts.object_stride == 0u && opts.kind != 2u && opts.kind != 3u && id < live) {
        ulong drawn = ulong(result.args[0]) * result.args[1];
        if ((opts.count_work & 1u) != 0u) {
            atomic_fetch_max_explicit(clamps + 16, result.args[1], memory_order_relaxed);
            atomic_fetch_max_explicit(clamps + 17, uint(min(drawn, 0xfffffffful)), memory_order_relaxed);
        }
        if (result.args[1] > (1u << 20) || drawn > (1ul << 26)) {
            result.args[0] = 0u;
            result.args[1] = 0u;
            atomic_fetch_add_explicit(clamps, 1u, memory_order_relaxed);
            if ((opts.count_work & 1u) != 0u) atomic_fetch_add_explicit(clamps + 20, 1u, memory_order_relaxed);
        }
    }
    if (opts.object_stride != 0) {
        uint n = (result.args[0] / 3u) * 3u;
        uint instances = result.args[1];
        uint groups = n / opts.object_stride + uint(n % opts.object_stride != 0);
        // Keep malformed GPU records from spawning unbounded mesh work.
        if (n == 0 || instances == 0 || n > (1u << 24) || instances > 65535u ||
            ulong(n) * instances > (1ul << 26) || groups > 65535u || ulong(groups) * instances > (1ul << 20)) {
            n = 0;
            instances = 0;
        } else {
            result.grid[0] = groups;
            result.grid[1] = instances;
            result.grid[2] = 1;
        }
        result.args[0] = n;
        result.args[1] = instances;
        for (uint i = 0; i < 6; ++i) result.draw_info[i] = opts.draw_info[i];
    }
    // The work each live record asks for after the bounds above, counted for the frame
    // profile (`IndirectCounts`): a mesh record's groups, a dispatch's groups, a draw's
    // instances. These are what the title's GPU culling decided to draw.
    if ((opts.count_work & 1u) != 0u && id < live) {
        if (opts.kind == 2u || opts.kind == 3u) {
            uint work = result.args[0] * result.args[1] * result.args[2];
            if (work != 0u) {
                if (opts.kind == 3u) atomic_fetch_add_explicit(clamps + 1, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(clamps + (opts.kind == 3u ? 2u : 3u), work, memory_order_relaxed);
            }
        } else if (result.args[0] != 0u && result.args[1] != 0u) {
            atomic_fetch_add_explicit(clamps + 4, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(clamps + 5, result.args[1], memory_order_relaxed);
        }
    }
    // Every dispatch record the CPU encodes, by whether it launches a group:
    // zero-group indirect dispatches (empty bins) still pay their launch.
    // Bit 1 of count_work tags ray-resolve dispatches (`tag_ray_resolve`).
    if ((opts.count_work & 1u) != 0u && opts.kind == 2u) {
        bool empty = result.args[0] == 0u || result.args[1] == 0u || result.args[2] == 0u;
        uint at = ((opts.count_work & 2u) != 0u ? 8u : 6u) + (empty ? 1u : 0u);
        atomic_fetch_add_explicit(clamps + at, 1u, memory_order_relaxed);
        // Ray-resolve records again: the groups the non-empty ones launch
        // and how many had their grid bounded above.
        if ((opts.count_work & 2u) != 0u) {
            if (!empty) atomic_fetch_add_explicit(clamps + 14, result.args[0] * result.args[1] * result.args[2], memory_order_relaxed);
            if (clamped) atomic_fetch_add_explicit(clamps + 15, 1u, memory_order_relaxed);
        }
        // Bit 2 tags the dispatches of a probed encoder (`tag_particle`):
        // their records again by emptiness and the groups they launch.
        if ((opts.count_work & 4u) != 0u) {
            atomic_fetch_add_explicit(clamps + (empty ? 11u : 10u), 1u, memory_order_relaxed);
            if (!empty) atomic_fetch_add_explicit(clamps + 12, result.args[0] * result.args[1] * result.args[2], memory_order_relaxed);
        }
        // Bits 16..23 tag a 1-based per-submission head slot (`tag_empty_head`,
        // `VICTORY_METAL_BARRIER_ACCESS_CENSUS=1`): empty records count in
        // `clamps[21..149]`. Zero when off (no atomic executed).
        uint head_slot = (opts.count_work >> 16u) & 0xffu;
        if (empty && head_slot != 0u && head_slot <= 128u) {
            atomic_fetch_add_explicit(clamps + 20u + head_slot, 1u, memory_order_relaxed);
        }
    }
    dst[id] = result;
}
