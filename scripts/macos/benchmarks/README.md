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
