# MetalVI frame-cost benchmarks

Run the CPU comparison from the repository with Python 3.12 or later and the project's Rust toolchain. Both revisions must be available locally.

```sh
python3 scripts/macos/bench-frame-prep.py c7827665 914dd287 --trials 9 --jobs 2 --output /tmp/frame-cpu.json
```

The harness exports each committed revision into a temporary directory, adds the same synthetic fixtures, and builds both with Cargo's release profile. It checks the revision embedded in the binary, verifies fixture results, warms both binaries and alternates their execution order. Its JSON contains all samples, median, p95, range and the median speed ratio. Queue measurements use nanoseconds per packet. The remaining CPU measurements use nanoseconds per fixture batch. Host scheduling affects the contended queue, so repeat close results under an idle system. To reuse compiled dependencies, set `CARGO_TARGET_DIR` to an external build directory.

The Metal benchmark requires Apple Silicon, the macOS Metal SDK, Swift, the project GPU status tool and an idle GPU worker. Run it from a checkout containing the direct D16S8 path.

```sh
python3 scripts/macos/bench-depth-transfer.py --output /tmp/frame-depth.json
```

It reads both MSL implementations from the renderer and times full shadow-to-native and native-to-shadow round trips. Each of eleven alternating samples per path contains four round trips. Device timestamps exclude pipeline creation and CPU timing overhead. Readbacks compare packed depth and stencil bytes at three sizes, including an array slice and a nonzero mip. Setup, dispatch, parity or GPU health errors fail the test. The JSON retains the raw timings.

For frame delivery, compare recorded native presents on the same binary pair with identical input, seed cache, graphics settings and profiling. Inspect scene and draw coverage and report how many native frame intervals exceeded 8.3 ms. A microbenchmark measures only its selected operation.

The Windows-only `bench_root_extent_reads` test exercises the actual recording code with one or four reader threads, including overlapping registrations by a writer. Build the optimized test executable with `scripts/macos/check.sh --msvc-test-build --release -p victory-gpu --lib`, then run it under the configured Wine prefix with `bench_root_extent_reads --ignored --nocapture --test-threads=1`. The accompanying `root_extent_sees_overlapping_registrations_and_address_reuse` regression checks that address reuse changes the observed bounds. The reported comparison is wall time per aggregate read of a repeated root: the original required lock and range lookup versus the complete cached extent path. It measures a hot repeated address; a changed root address still performs a lookup.

## Compute shader A/B (`shader_ab_bench.m`)

`scripts/macos/bench-shader-ab.sh` checks one `victory-shader` change on one compute shader in a second or two, with no Wine, game or shader cache. It builds `shader_ab_bench.m` into `/tmp/shader_ab_bench` (`SHADER_AB_BIN`), rebuilds it when the source, the converter header or the flags change, and passes its arguments through. First check the harness:

```sh
scripts/macos/bench-shader-ab.sh --self-test
```

The self-test runs two inline MSL kernels. The identical pair must give `VERIFY: PASS` and a timing line. The pair that differs in one bit must give `VERIFY: FAIL` at dword 777 of `u0` and exit 1.

Compare two translations of the same shader, for example from `VICTORY_EMIT_DUMP=<dir> victory translate --list` before and after the change:

```sh
scripts/macos/bench-shader-ab.sh --base-dxil base.dxil --new-dxil new.dxil --grid 120,68,1
```

Each DXIL goes through Metal Shader Converter as in `native/victorymetal/src/unix/msc_unix.c`. The tool uses root signature 1.1 with both heaps directly indexed. The defaults are `--compat 0x20d`, `--gpu-family apple9`, `--deploy 15.0` and `--desc-flags 0x0`. It loads `libmetalirconverter.dylib` at run time from `--irconverter-lib`, `METAL_IRCONVERTER_LIB`, `/usr/local/lib` or `/opt/homebrew/lib`. The root layout is victory's (`root_layout_into`): user-data constants, root CBVs, root SRVs and root UAVs. It is derived from the DXIL's `PSV0` bindings, with `--user-dwords` (default 64) constants. Give `--root const:N,cbv:R,srv:R,uav:R,tsrv:R,tuav:R` to set the layout yourself. `--root` is required for `--base-metallib/--new-metallib`, which also need `--threads`. Otherwise threads come from the converter's reflection. `--grid` counts threadgroups, as D3D `Dispatch` does.

The bindings follow the backend. The view heap is at buffer 0, the sampler heap at buffer 1, and the top-level argument buffer at buffer 2, made immutable when `--pso-hints on`. Every view heap slot holds a buffer view and a valid dummy texture (`--heap-tex 2d|2darray|3d|cube|buffer`, `--slot-tex I:KIND`), so both buffer and texture reads find a resource. Each one-view table gets its own buffer. Root CBVs are 64 KiB. Our root SRVs and UAVs (`t255`, `t254`, `t240`, `u253`, `u231`) get 16 MiB of zeros, except that `t255` holds `--view-stride` for each heap slot. `t241` points at the sampler heap. Buffers hold deterministic patterns from `--seed`: user data and CBVs are `small` (0..15, safe as heap indices), and views are `edge` (0.0, -0.0, ±1, NaN, ±Inf, subnormals, boundary integers, floats and random words). Change these with `--fill-user`, `--fill-cbv` and `--fill-buf`, or set leading user dwords with `--user-data`.

Both arms get identical copies of every buffer and texture. Each of `--verify-runs` (default 3) resets both arms, dispatches once and compares every buffer and texture byte for byte. `--ulp N` accepts float dwords within N ulp. A mismatch prints the buffer, byte offset, dword and both values as hex and float, and exits 1. Exit 4 means an arm disagrees with its own first run; atomics or races make a shader nondeterministic. Exit 3 means a command buffer failed. The usual cause is a heap index or address taken from synthetic data, so retry with `--fill-cbv zero --fill-user zero` or an explicit `--user-data`. Then `--iters` (default 200, after `--warmup` 20) pairs of command buffers run as A B A B. `TIMING` reports p50, p90 and min of `GPUEndTime - GPUStartTime` per dispatch (`--batch N` dispatches per command buffer) and the p50 delta. `SHADER_AB_RESULT` repeats everything, including each PSO's `maxTotalThreadsPerThreadgroup`, `threadExecutionWidth` and `staticThreadgroupMemoryLength`, on one line for scripts.

Synthetic inputs do not cover every path a real frame takes, and the timing shows one shader with these bindings, not the frame. Use `--verify-only` to check equivalence alone, and `--save-metallib PFX` to keep both converted libraries.
