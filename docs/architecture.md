# Architecture

```
 user's files (outside repo)             VIctory / MetalVI
 ───────────────────────────             ─────────────────────────────────────────
 game assets ──────────────────────────► victory-pipeline + victory-game
                                         (victory-formats, victory-shader)
                                                    │
                                                    ▼
                                         cache_dir: converted data
                                                    │
 game executable ─► victory-loader ────► title code (native x86-64 / Rosetta 2)
                    prepare, map, bind      │ imports
                                            ▼
                                         victory-hle ── host Windows / Wine
                                            │ D3D12.X
                                            ▼
                                         victory-gpu ─┬─► host D3D12 (Windows / GPTK)
                                            │         └─► victory-metal ─► native/victorymetal
                                            │             (Wine unixlib: victorymetal.dll/.so
                                            │              + libvictorymsc.dylib → Apple Metal)
                                            │ shaders at pipeline creation
                                            ▼
                                         victory-shader ◄─► cache_dir
```

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive, memory).
Converting them ahead of time from files is only a warm-up.

## Crates

| Crate | Role |
|-------|------|
| `victory-core` | config, asset-policy guard, logging |
| `victory-flags` | registry of `VICTORY_*` switches (owner, wave, TTL, default); `flag_var!` reads a registered one |
| `victory-pe` | read-only PE32+ and import-library analysis |
| `victory-loader` | prepare, map, bind and start the title image |
| `victory-hle` | console API implementations, host pass-through policy |
| `victory-gpu` | D3D12.X objects, command lists, GPU memory → host D3D12 or native Metal (`backend/metal*.rs`) |
| `victory-metal` | Rust bindings to `victorymetal` Wine unixlib, Metal Shader Converter, binary archives, MetalFX |
| `victory-shader` | Xbox RDNA2 shader containers → DXIL / Metal-compatible shaders |
| `victory-formats` | GPU texture layouts (sizes, GFX10 tiling/detiling), XMA/Opus audio codecs, CPU BCPack decoder |
| `victory-pipeline` | converter trait, content-addressed cache |
| `victory-game` | title-specific formats, build identities, hooks |
| `apps/victory` | command-line front end (`victory.exe`) |
| `native/victorymetal` | Wine unixlib bridge (`victorymetal.dll` PE + `victorymetal.so` Mach-O + renamed `libvictorymsc.dylib`) |
| `xtask` | asset-policy check, git hooks |
| `tests/fixtures/hle-probe` | a stand-in "title" (our own code) for loader tests |

Everything except `victory-game` is platform-level and can be tested with
any Xbox Series title.

## Native Metal Backend (`VICTORY_METAL=render`)

On macOS (Apple Silicon under Rosetta 2 + Wine), `victory-gpu::backend` routes
D3D12.X work directly to Apple Metal through `victory-metal` and `native/victorymetal`
(built via `native/victorymetal/build.sh` into `native/victorymetal/build/wine-stage/`):

| Module (`crates/victory-gpu/src/backend/`) | Role |
|--------------------------------------------|------|
| `metal.rs`, `metal_heap.rs`, `metal_map.rs` | Device, UMA/heap allocation, D3D12-to-Metal format/state mapping |
| `metal_render.rs`, `metal_render_map.rs` | Command list translation, render/compute/mesh encoding, submission pipelining |
| `metal_pso_worker.rs` | Background parallel PSO compilation pool with priority & blocking timeouts |
| `metal_texture.rs`, `metal_views.rs`, `metal_detile.rs` | Placed textures, UAV/SRV views (incl. RGB9E5/depth companions), GFX10 detiling |
| `metal_fx.rs`, `metal_window.rs` | MetalFX temporal upscaling / frame interpolation, native CAMetalLayer present |
| `metal_ambient.rs` | Ray-off indirect/ambient lighting probes |
| `metal_shutdown.rs` | `VICTORY_EXIT_AFTER_SECS` timer, bounded GPU drain, binary archive flush |
| `metal_telemetry.rs`, `metal_render_trace.rs` | Dropped-work counters, PresentX ordering, selective pass tracing |

### Guest buffer wrapping

Physical mappings with consecutive section offsets still use a permanent alias.
A fully mapped scatter range can instead use a no-copy buffer over its guest
address. A mapped-run
index excludes holes, and the wrapper cache normally uses 2 MiB windows.
A root SRV/UAV has no encoded length, so the runtime keeps its actual accessible
resource extent, clamped only by the contiguous mapped run; a root naming no
known resource keeps a 4 MiB cap. An indivisible view
larger than 2 MiB needs one contiguous GPU address across the entire view. Its
wrapper covers the canonical 2 MiB grid intervals touched by the request,
clamped to the mapped run. Covering wrappers are reused even if their start
lies before the request's first grid interval. A guest wrapper is at most
16 MiB (`VICTORY_METAL_GUEST_WRAP_MAX_MIB`, 2–256): past that the request alone
is wrapped if it fits, otherwise the range is staged like a scatter range, so
one view never wraps a whole pool. CBVs retain
their 64 KiB limit. Explicit buffer views retain their requested bounds and
fall back if they include holes.

A remap invalidates guest snapshots and re-encodes affected heap slots in place.
The refresh holds only the mapping shards of the changed ranges; a range on a
busy shard, or a slot whose wrapper was refused only because its mapping lock
was busy, keeps its previous entry and its old wrapper and is retried on the
next pass (`guest_remap_defers`).
Recorded guest root addresses and explicit buffer bindings are refreshed on
submission when their original cached span has been evicted. An argument that
cannot be resolved again never drops its command: a root or geometry vertex
entry becomes null and a vertex buffer unbound, as when recording, while index,
indirect and copy buffers keep their recorded (still resident) binding
(`guest_submit_nulls`). Retired wrappers
remain resident through the last submission that could reach them. Wrapped
title memory has a default 5 GiB budget (`VICTORY_METAL_WRAPPED_BUDGET_MIB`).
Pressure retires the oldest eligible wrappers, invalidating and rebinding
affected slots at a GPU-idle submission boundary. The combined Metal
allocation ceiling is the lesser of 21 GiB and 75% of the recommended
working set. Writable
scatter fallback remains disabled when a range cannot be wrapped directly.
The frame counters `guest_wraps`, `guest_wrap_bytes`, `guest_rewraps`
(invalidated cached spans), and `guest_hole_fallback` (holes, oversized or
failed guest wraps) report this path.

For macOS verification commands see `scripts/macos/check.sh`. For live single-GPU
test runs see `~/metalvi-runtime/run-worker.sh`, `scripts/macos/gpu-status.py`,
and `scripts/macos/analyze-run.py`.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `victory-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. an export of a DLL the title ships beside its executable, mapped like
   the executable (only DLLs neither of the above serves);
4. a generated stub that names the import when called (`--unimplemented
   trap` breaks into the debugger and aborts; `zero` logs once and returns 0).

`LoadLibrary*` of a console-only DLL we implement (e.g. `xgameruntime.dll`)
returns a pseudo handle; `GetProcAddress` on it finds our functions.
`LoadLibrary*` of a title DLL returns its mapped image, mapping it first if
nothing imports it. By name, as by import, a title gets only host DLLs
`HostPolicy` passes through, and `GetProcAddress` on one returns our
override where import binding would.
`QueryApiImpl` hands out our runtime objects by provider and interface id
(`victory-hle::modules::xgameruntime` lists the areas); online areas answer
as an offline console. Game saves are files under `VICTORY_DATA_DIR`.

Title storage is a drive on the console, and titles build paths on that.
`victory-hle::modules::files` binds every path-taking title import
(kernel32 and the C/C++ runtime) and rewrites paths on a virtual drive to
the host folder behind it; persistent local storage is one such drive over
a folder under `VICTORY_DATA_DIR`. Other paths reach the host unchanged.

An exe's code reaches its static TLS as slot 0; mapped as a DLL it gets
another slot, so the loader redirects those loads (`victory-loader::tls`).
`victory run --execute` installs a crash reporter that names faults as
`module+rva` and unwinds the faulting thread's stack
(`victory-loader::crash`).

`victory census` shows this classification without running anything (it
does not map title DLLs; `victory run` without `--execute` does).

## Shaders

`victory_shader::ir::build` turns a native program into SSA, one
instruction per machine instruction. `victory_shader::structure` then
removes EXEC: lane masks become per-lane booleans, wave-wide mask tests
become per-lane branches, and vector instructions keep a guard only where
a lane can reach them with its EXEC bit clear. `victory_shader::resource`
traces each descriptor and scalar memory address to the root parameter it
comes from (table, heap, root descriptor or constant). A descriptor a
waterfall loop reads from the first lane (`v_readfirstlane_b32`) is traced
to the per-lane load or choice that gives each lane its own (a mask's
`v_cndmask_b32`, or an if/else whose arms each set it: traced on the paths
the lanes take, from structurisation), and accessed with a non-uniform heap
index in one pass. `victory translate`
runs every shader it finds (containers, SGD5 files) through these and
lists what they cannot handle yet.
