<p align="center">
  <img src="docs/logo.png" alt="MetalX logo" width="180">
</p>

<h1 align="center">MetalX</h1>

<p align="center">
<b>An open-source research runtime for running the Xbox Series build of Grand Theft Auto VI on Apple Silicon Macs, with a native Metal renderer, zero-copy unified memory, MetalFX upscaling &amp; frame generation, and native hardware ray tracing.</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Wine · Metal · MetalFX · Metal Shader Converter
</p>

<p align="center">
<img alt="Status: in active development" src="https://img.shields.io/badge/status-in%20active%20development-orange">
<img alt="Native Metal 3D Rendering" src="https://img.shields.io/badge/3D%20rendering-native%20Metal-brightgreen">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="Native Metal RT" src="https://img.shields.io/badge/ray%20tracing-native%20Metal%20RT-blue">
<img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

> **Bring your own game.** MetalX contains **no game files, assets, keys or proprietary DLLs**, and never will. It runs only from a copy of the game that **you legally own and dumped yourself**. It doesn't download, decrypt or unpack anything, and it contains nothing for getting around DRM. See [Legal](#legal).

---

## The short version

Most attempts to run console games on a Mac stack translation layers: the game's D3D12.X calls are translated to PC D3D12, which Apple's D3DMetal translates again into Metal. On a Mac that stack has to pretend the GPU is a discrete card, so the console's **unified memory** gets emulated by copying and hashing gigabytes every frame. We measured about 1.4 GB uploaded and 7.5 GB compared per frame, which caps that design at **about 1–2 FPS in 3D, however much you optimise it**.

Apple Silicon *has* unified memory, just like the console. **MetalX drops the second translation layer.** Its renderer talks to **Metal directly** and hands the game's own memory to the GPU **without copying** (`newBufferWithBytesNoCopy` + `MTLResidencySet`). Shaders compile through **Apple's Metal Shader Converter** (linked in-process) and a Direct MSL path, backed by on-disk binary PSO archives. The ceiling is set by the GPU and submission overhead, not by memcpy.

**Where it stands (December 2026):** full native Metal 3D rendering (`VICTORY_METAL=render`) is working end-to-end — compute, graphics (VS/PS), mesh/amplification pipelines, indirect draws, zero-copy GPU texture detiling, MetalFX upscaling + Frame Generation, native Metal hardware ray tracing (BLAS/TLAS + lifted RT shaders), and a native macOS GUI launcher. On an Apple M3 Max (with Frame Generation off, zero cold-PSO hitches, zero GPU faults), 3D runs at **18.0–18.9 FPS sustained (up to 32.3 FPS in light scenes)** on Xbox Series S and **13.5–15.9 FPS sustained (up to 25.8 FPS peak)** on Xbox Series X with native hardware ray tracing enabled. Enabling MetalFX Frame Generation (`VICTORY_METALFX_FG=1`) interpolates presentation up to ~2× display rate (~30–36+ FPS perceived on Series S).

---

## Performance & FPS (Apple M3 Max)

Measured on an **Apple M3 Max (macOS 15+)** across clean zero-hitch 3D runs (`300–366` 3D frames, `0` GPU faults, `0` swapouts, `cold_pso_flag=0`, `VICTORY_METALFX_FG=0` raw native frames unless noted):

| Profile / Path | Resolution & Features | Sustained 3D FPS (p50 / Mean) | Frame Time (p50 / Mean) | Peak / Scene Breakdown (p50) | GPU Busy |
| --- | --- | --- | --- | --- | --- |
| **D3DMetal (legacy two-layer path)** | Copy + hash unified memory emulation | **~1–2 FPS** | ~500–1000 ms | — | Copy-bound |
| **Boot, menus & loading (2D)** | Native Metal / Wine | **30 FPS** *(title cap)* | ~33 ms | Unlockable via `VICTORY_FRAME_INTERVAL_MS=0` | — |
| **Native Metal — Xbox Series S** | `720p → 1080p` MetalFX Temporal, RT off, FG off, warm PSO (`r4k-ss-clean`) | **18.9 FPS** p50 / **18.0 FPS** mean | `53 ms` p50 / `55.6 ms` mean | Light: **up to 32.3 FPS** (`31 ms`)<br>Mid: **21.3–25.0 FPS** (`40–47 ms`)<br>Heavy: **17.2–17.5 FPS** (`57–58 ms`) | `47.6 ms/f` |
| **Native Metal — Xbox Series X (Native RT)** | `1440p`, Native Metal Hardware RT (`VICTORY_RT=native`), FG off, warm PSO (`r4k-b0-qos-ab` / `r4k-sh1a-remat-ab`) | **14.9–15.9 FPS** p50 / **13.5–14.1 FPS** mean | `63–67 ms` p50 / `70.8–74.2 ms` mean | Peak 2s window: **25.8 FPS** (`38.8 ms`)<br>Light: **24.4 FPS** (`41 ms`)<br>Mid: **16.9 FPS** (`59 ms`)<br>Heavy: **14.1 FPS** (`71 ms`) | `59.6 ms/f` |

**Performance notes:**
- **Series S breakthrough (`r4k-ss-clean`):** clean warm PSO archive (`held_ms=254 ms`, `0` cold PSO hitches, `0` swapouts) cuts GPU busy time to **`47.6 ms/frame`** and delivers **18.9 FPS** median / **18.0 FPS** mean raw native 3D frames (**21–25 FPS** in mid scenes, hitting the title's **~30–32 FPS** ceiling in light scenes).
- **Series X Native RT progress:** frame times dropped from **`100.7 ms` mean / `89.5 ms` p50 (`9.9–11.2 FPS`)** down to **`70.8–74.2 ms` mean / `63–67 ms` p50 (`13.5–15.9 FPS`, peaks up to `25.8 FPS`)** with zero visual regression via 14 default-on runtime/GPU optimizations, Apple Silicon P-core QoS scheduling, warm binary PSO archives, and PGO builds.
- **Async compute overlap:** enabling `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1` achieves up to **46% compute/render overlap** (`4.8 ms/frame` hidden on GPU).
- **MetalFX Frame Generation:** all numbers above are **raw native rendered frames** (`VICTORY_METALFX_FG=0`). Enabling `VICTORY_METALFX_FG=1` activates native `MTLFXFrameInterpolator`, inserting an interpolated frame before each real present to boost perceived smoothness up to ~2× display rate (~30–36+ FPS on Series S; see [MetalFX Upscaling & Frame Generation](#metalfx-upscaling--frame-generation)).
- **Current bottlenecks:** frame time is split between GPU compute/RT workloads (`~48–60 ms/f`) and CPU submission/encoding (`metal-submit` + `refresh`). Active work targets cutting both below `33 ms` (steady 30+ raw native FPS) and beyond.

---

## Architecture

### Two ways to get a console game onto a Mac

```mermaid
flowchart LR
    subgraph OLD["Typical stack: two translation layers"]
        direction TB
        A1["Game x86-64 code<br/>(Rosetta 2)"] --> A2["D3D12.X → PC D3D12<br/>translator"]
        A2 --> A3["D3DMetal<br/>(D3D12 → Metal)"]
        A3 --> A4["Metal"]
        A5[("Console unified memory")] -. "copy + hash<br/>GBs every frame" .-> A2
    end
    subgraph NEW["MetalX: one direct path"]
        direction TB
        B1["Game x86-64 code<br/>(Rosetta 2)"] --> B2["victory-gpu<br/>recorded commands + RT + MetalFX"]
        B2 --> B3["victorymetal unixlib<br/>(Wine → Metal)"]
        B3 --> B4["Metal / Apple GPU"]
        B5[("Game memory")] == "zero-copy<br/>newBufferWithBytesNoCopy" ==> B4
    end
```

### Inside MetalX

```mermaid
flowchart TB
    subgraph WIN["Windows side: under Wine + Rosetta 2"]
        L["victory-loader<br/>PE loader · console-insn patch · masked-store fix"]
        H["victory-hle<br/>kernel · xmem · DirectStorage · XAsync · GameInput · audio"]
        S["victory-shader<br/>RDNA2 ISA → DXIL / Direct MSL recompiler · RT lift"]
        G["victory-gpu<br/>D3D12.X runtime · heaps · textures · Metal renderer · MetalFX · RT"]
        M["victory-metal<br/>safe Rust Metal API · zero-copy chunks · residency · PSO archives"]
    end
    subgraph MAC["macOS side"]
        U["victorymetal.so<br/>Wine unixlib (from dxmt)"]
        C["Metal Shader Converter<br/>DXIL → metallib, in process"]
        MT["Metal / MetalFX / Hardware RT (Apple GPU)"]
    end
    T["Game executable<br/>(your own copy)"] --> L --> H
    H --> G
    S --> G
    G --> M -- "__wine_unix_call" --> U
    U --> C
    U --> MT
```

## Status at a glance

| Area | State |
| --- | --- |
| Boot, menus, loading screens | ✅ 20–30+ FPS |
| Into the 3D world, opening mission | ✅ Working end-to-end on native Metal |
| Full 3D rendering on Metal (VS/PS/mesh/amplification/indirect/present) | ✅ Working (`VICTORY_METAL=render`) |
| Compute shaders & GPU texture detiling (zero-copy) | ✅ Working, byte-exact against CPU reference |
| Native Metal Hardware Ray Tracing (BLAS/TLAS + lifted shaders) | ✅ Working on Apple Silicon (`VICTORY_RT=native`, `VICTORY_METAL_NATIVE_RT=1`) |
| MetalFX Upscaling (Temporal & Spatial) + Frame Generation | ✅ Working (`VICTORY_METALFX`, `VICTORY_METALFX_FG`) |
| Binary PSO archive & compile splash gate | ✅ Working (~250 ms splash hold on warm cache, 0 cold PSO hitches) |
| macOS GUI Launcher (`launcher/macos`) | ✅ Working (`MetalVI Launcher.app`, profiles, warm-up, saves) |
| Stability | ✅ 0 GPU faults across steady 300–360+ frame runs; Rosetta masked-store & Wine fixes landed |
| 30+ FPS performance target | 🚧 In progress (currently **18.0–18.9 FPS** sustained on Series S, **21–32 FPS** in mid/light scenes, **13.5–15.9 FPS** on Series X Native RT with peaks to **25.8 FPS** on M3 Max, FG off) |

---

## Building and running on macOS

### 1. Prerequisites

- **Hardware & OS:** Apple Silicon Mac (M1 or newer; M3+ recommended for Apple9 shader tuning and hardware ray tracing), **macOS 15+**, with **Rosetta 2** installed (`softwareupdate --install-rosetta`).
- **Wine:** A macOS Wine build with `macdrv_functions` (`x86_64-unix/winemac.so` and `ntdll.so`) — e.g. GameHub Wine-Proton or CrossOver — plus Apple's Game Porting Toolkit (`GPTK`) when launching via `scripts/run-mac.sh`.
- **Apple's Metal Shader Converter:** Install from Apple Developer Downloads so `/usr/local/lib/libmetalirconverter.dylib` is present. MetalX does not redistribute it; `native/victorymetal/build.sh` links against your local copy.
- **Rust & build tools** (`rust-toolchain.toml` pins Rust `1.100.1`):
  ```bash
  brew install zig llvm@22 lld@22
  rustup target add x86_64-pc-windows-gnullvm
  cargo install cargo-zigbuild
  ```
- **Your own legal dump of the game**, stored **outside** this repository.

### 2. Clone and build

```bash
git clone https://github.com/saltignefer/MetalX.git
cd MetalX

# Build victory.exe (Windows x86_64 PE binary executed under Wine + Rosetta 2)
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked

# Build and install the native Metal Wine unixlib (victorymetal.dll, victorymetal.so, libvictorymsc.dylib)
# Set WINE_ROOT if not auto-detected from GameHub or CrossOver:
WINE_ROOT="/path/to/your/wine" native/victorymetal/build.sh --install
```

*(Optional)* Install the asset-policy pre-commit hook and run the fast host check suite:
```bash
cargo xtask install-hooks
scripts/macos/check.sh --fast
```

### 3. Option A — Run with the macOS GUI Launcher

Build and package the native macOS launcher app into any directory **outside** the repository:

```bash
mkdir -p ~/metalx-apps
launcher/macos/package.sh ~/metalx-apps
open ~/metalx-apps/"MetalVI Launcher.app"
```

The launcher provides:
- Built-in profiles (`series-s-wave7` with MetalFX Temporal, `series-x-rt` with Native Metal RT, `series-s-wave6`)
- Per-profile isolated shader & PSO caches with one-click warm-up
- MetalFX mode & Frame Generation toggles, runner selection, and save management

> **Packaging a standalone plug-and-play `.dmg` release:** see [docs/standalone-macos-launcher.md](docs/standalone-macos-launcher.md) for the full contributor/agent implementation and release guide (direct `Kind::Play` Wine launch without external scripts, bundling `victory.exe` + `victorymetal`, auto-provisioning Apple MSC, and GitHub Release packaging).

### 4. Option B — Run from the command line

#### Step 4.1: Configure paths (outside the repository)

Create a runtime directory outside the repo (for example `~/metalvi-runtime`) and copy `victory.example.toml` to `~/metalvi-runtime/victory.toml`:

```toml
[paths]
game_dir = 'Z:\Users\<you>\path\to\your\game_dump'
cache_dir = 'Z:\Users\<you>\metalvi-runtime\cache'
data_dir = 'Z:\Users\<you>\metalvi-runtime\data'
test_titles = []
```

#### Step 4.2: Pre-warm Metal shaders and PSO archive

Pre-warming translates RDNA2 shaders and fills the binary Metal pipeline archive before first launch, avoiding compilation hitches in 3D:

```bash
cd ~/metalvi-runtime

VICTORY_METAL=render \
VICTORY_METAL_ARCHIVE=1 \
VICTORY_MSC_GPU_FAMILY=apple9 \
VICTORY_MSC_DEPLOY_TARGET=15.0 \
/path/to/MetalX/scripts/run-mac.sh \
  /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal --jobs 6 2>&1 | tee warm.log
```

*(For M1/M2 Macs, omit `VICTORY_MSC_GPU_FAMILY=apple9`.)*

#### Step 4.3: Launch the game

**Preset 1 — Xbox Series S (`720p → 1080p` MetalFX Temporal, fastest):**
```bash
cd ~/metalvi-runtime

VICTORY_METAL=render \
VICTORY_METAL_NATIVE=1 \
VICTORY_METAL_ARCHIVE=1 \
VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=temporal \
VICTORY_METALFX_FG=0 \
VICTORY_RT=log \
VICTORY_NATIVE_1440P=0 \
VICTORY_MSC_GPU_FAMILY=apple9 \
VICTORY_MSC_DEPLOY_TARGET=15.0 \
VICTORY_NO_HANG_WATCHDOG=1 \
WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh \
  /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-s \
  'Z:\Users\<you>\path\to\your\game_dump\game_scarlett_master.exe' 2>&1 | tee run-ss.log
```

**Preset 2 — Xbox Series S + MetalFX Frame Generation (smoother display rate):**
Use the Series S command above and set:
```bash
VICTORY_METALFX=temporal \
VICTORY_METALFX_FG=1 \
VICTORY_METALFX_SHARPEN=0.35
```

**Preset 3 — Xbox Series X + Native Metal Hardware Ray Tracing (`1440p`, M3+ recommended):**
```bash
cd ~/metalvi-runtime

VICTORY_METAL=render \
VICTORY_METAL_NATIVE=1 \
VICTORY_METAL_ARCHIVE=1 \
VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=off \
VICTORY_METALFX_FG=0 \
VICTORY_RT=native \
VICTORY_METAL_NATIVE_RT=1 \
VICTORY_RT_LIFT=1 \
VICTORY_METAL_RT_FAST_AS=1 \
VICTORY_NATIVE_1440P=1 \
VICTORY_MSC_GPU_FAMILY=apple9 \
VICTORY_MSC_DEPLOY_TARGET=15.0 \
VICTORY_NO_HANG_WATCHDOG=1 \
WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh \
  /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x \
  'Z:\Users\<you>\path\to\your\game_dump\game_scarlett_master.exe' 2>&1 | tee run-sx-rt.log
```

> **Tip:** Always pipe through `2>&1 | tee`: under Wine, redirecting directly with `>` can drop console output.

---

### MetalFX Upscaling & Frame Generation

MetalX integrates Apple's MetalFX directly inside the native Metal backend (`crates/victory-gpu/src/backend/metal_fx.rs`):

- **Upscaling (`VICTORY_METALFX`):**
  - `temporal` *(default)*: intercepts the title's upscaling dispatch and runs `MTLFXTemporalScaler` using color, depth, and motion vectors.
  - `spatial`: runs `MTLFXSpatialScaler` when temporal history is undesired.
  - `off`: passes upscaling back to the title's native path (recommended when running native `1440p` on Series X without upscaling).
- **Frame Generation (`VICTORY_METALFX_FG=1`):**
  - Runs Apple's `MTLFXFrameInterpolator`, pairing with the active `MTLFXTemporalScaler` to reuse its motion data and emit an interpolated frame ahead of each real present.
  - Automatically caps `VICTORY_METAL_MAX_IN_FLIGHT` to `1` (`CAMetalLayer` uses 2 drawables per real frame when interpolating) so frame pacing remains stable without stalling `nextDrawable`.
  - Keep `VICTORY_METALFX_FG=0` when benchmarking raw engine frame times, and enable `VICTORY_METALFX_FG=1` (ideally paired with `VICTORY_METALFX=temporal`) for smoother interactive playback.
- **Post-upscale finish:**
  - `VICTORY_METALFX_SHARPEN=<0.0..1.0>`: optional contrast-adaptive sharpening on tone-mapped output.
  - `VICTORY_METALFX_OUTPUT=rgba16`: optional RGBA16 intermediate output path (without sharpening).

### macOS audio

Some Wine builds resize the CoreAudio device using the stream's frame count. A 48 kHz game stream on a 44.1 kHz device can then repeatedly restart with `AUDCLNT_E_BUFFER_TOO_LARGE`. The CoreAudio patch keeps the device's buffer size for shared playback and waits for enough space before signaling a render event.

Apply [the CoreAudio patch](scripts/macos/wine-coreaudio.patch.txt) to your Wine source, rebuild its x86_64 `winecoreaudio.so`, stage it into a separate Wine root, and point `WINE_ROOT` at it:

```bash
patch -d "$WINE_SOURCE" -p1 < scripts/macos/wine-coreaudio.patch.txt
scripts/macos/stage-wine-coreaudio.sh "$WINE_ROOT" "$PATCHED_WINECOREAUDIO" "$WINE_STAGE"
export WINE_ROOT="$WINE_STAGE"
```

`VICTORY_AUDIO_MUTE` can be unset or `0` for playback, or `1` to feed silence while keeping audio timing active.

### Useful switches

| Variable | Values / Effect |
| --- | --- |
| `VICTORY_METAL` | `render` (full native Metal 3D renderer), `compute` (compute-only), or unset (D3DMetal) |
| `VICTORY_METAL_NATIVE` | `1` to enable native Metal window presentation |
| `VICTORY_METAL_ARCHIVE` | `1` to load/save Metal binary PSO archives in the cache directory |
| `VICTORY_METAL_COMPILE_SPLASH_GATE` | `1` to hold the first 3D frame behind the splash screen until shader/PSO queues drain |
| `VICTORY_METALFX` | `temporal` (default), `spatial`, or `off` |
| `VICTORY_METALFX_FG` | `1` to enable MetalFX Frame Generation (`0` = off, raw native frames) |
| `VICTORY_METALFX_SHARPEN` | `0.0`–`1.0` contrast-adaptive sharpening strength after MetalFX |
| `VICTORY_METALFX_OUTPUT` | `rgba16` for RGBA16 intermediate MetalFX output |
| `VICTORY_METAL_MAX_IN_FLIGHT` | Max presented frames in flight (`0`–`2`; automatically capped at `1` when FG is enabled) |
| `VICTORY_RT` | `native` (requires `VICTORY_METAL_NATIVE_RT=1` + `VICTORY_RT_LIFT=1`), `log`, or `off` |
| `VICTORY_METAL_NATIVE_RT` | `1` to arm native Metal BLAS/TLAS acceleration structures |
| `VICTORY_RT_LIFT` | `1` to lift title ray-tracing shaders onto native Metal RT structures |
| `VICTORY_METAL_ASYNC_COMPUTE_QUEUE` | `1` to overlap async compute work with render passes on a second Metal queue |
| `VICTORY_NATIVE_1440P` | `1` for 1440p render target (Series X), `0` for 720p/1080p (Series S) |
| `VICTORY_MSC_GPU_FAMILY` | `apple9` (M3/M4+) or omit for Apple7/8 defaults |
| `VICTORY_MSC_DEPLOY_TARGET` | macOS deployment target passed to MSC (e.g. `15.0`) |
| `VICTORY_METAL_FRAME_PROFILE` | `1` to emit per-frame GPU/CPU breakdown telemetry |
| `VICTORY_METAL_GPU_DETILE` | `0` to fall back to CPU texture detiling |
| `VICTORY_METAL_CACHE` | Custom directory for converted Metal shaders and PSO archives (must be outside repo) |
| `VICTORY_NO_HANG_WATCHDOG` | `1` to disable the game's internal hang watchdog during slow/cold runs |
| `VICTORY_AUDIO_MUTE` | `1` to mute audio output while preserving audio clock pacing |

### Keyboard controls

| Input | Action |
| :--- | :--- |
| `Enter` / `Space` | Confirm (A) |
| `Backspace` | Back (B) |
| `W` `A` `S` `D` | Left stick |
| `I` `J` `K` `L` | Right stick (camera) |
| Arrow keys | D-pad |
| `Q` / `E` | LB / RB |
| `Left Shift` / `Right Shift` | LT / RT |
| `Esc` | Menu |

---

## What's in this architecture

### Native Metal backend (`crates/victory-metal`, `crates/victory-gpu/src/backend`, `native/victorymetal`)
- **`victorymetal`**: a Wine unixlib forked from [3Shain/dxmt](https://github.com/3Shain/dxmt)'s `winemetal` (LGPL-2.1), bridging the Windows-side Rust runtime to Metal, MetalFX, and Metal Shader Converter via `__wine_unix_call`.
- **Zero-copy unified memory:** guest title memory is wrapped into no-copy `MTLBuffer` chunks kept resident via `MTLResidencySet` with automatic re-wrapping on remap and a bounded working-set budget.
- **Full 3D graphics + compute + mesh + ray tracing:** VS/PS/CS/MS/AS pipelines, indirect draw/dispatch translation, TBDR pass optimizations, GPU texture detiling (GFX10 swizzle modes), MetalFX Temporal/Spatial upscaling + Frame Generation, and native Metal hardware ray tracing.
- **Shader pipeline & binary PSO archives:** RDNA2 → DXIL → Apple Metal Shader Converter (plus Direct MSL emission) with on-disk binary PSO archives and a compile splash gate that holds initial 3D entry for ~250 ms when warm.

### Making Rosetta 2 and Wine behave
- **AVX masked-store race fix:** Under Rosetta 2, AVX masked stores (`vpmaskmovd/q`, `vmaskmovps/pd`) execute as whole-vector read-modify-writes, silently clobbering concurrent writes on masked-off lanes and corrupting the game's allocator. All 1,130 masked stores are rewritten at load time into per-lane plain stores (`crates/victory-loader/src/masked.rs`, from [VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS)).
- **Console CPU instruction patching:** `clzero`, `clwb`, `monitorx`/`mwaitx`, `rdpru`, `rdpid`, and SSE4a sites are emulated once and patched in place (`console_patch.rs`), cutting 3D trap rate from ~21,000/s to ~1,100/s.
- **Thread priority & Apple Silicon P-core QoS:** Host and title worker threads apply macOS Mach QoS / P-core precedence defaults to avoid E-core scheduling stalls.
- **Wine lock hygiene:** Avoids hot-path Wine file-metadata deadlocks and redundant page remaps under Wine's process-wide memory lock.

### Engineering & verification
- **Asset policy (`cargo xtask policy`):** Strict allowlist enforced by `.githooks/pre-commit` and CI so zero game assets or derived dumps ever enter the repo.
- **Static & formal verification:** `ast-grep` rules (`.ast-grep/rules/`), Z3 shader-rewrite proofs and TLA+ concurrency models (`scripts/formal/`), plus `loom` concurrency tests and `proptest` suites.

---

## Roadmap

- [x] **P0:** `victorymetal` unixlib, zero-copy memory chunks, residency sets, safe Rust Metal API
- [x] **P1:** Compute on native Metal, in-process MSC, descriptor heaps, textures, samplers, GPU detiling, disk cache
- [x] **Stability:** Rosetta masked-store race fix, console instruction patching, Wine metadata/remap fixes
- [x] **P2:** Full 3D rendering on native Metal (VS/PS/mesh/amplification pipelines, render passes, present)
- [x] **P3:** Indirect draws/dispatches, MetalFX Temporal/Spatial upscaling & Frame Generation, Native Metal Hardware Ray Tracing, macOS GUI Launcher
- [ ] **P4 (in progress):** Performance optimization toward steady 30+ FPS (`≤ 30 ms` Series S, lower GPU/CPU budgets on Series X Native RT)
- [ ] **Later:** Native ARM64 Wine + FEX, removing the Rosetta 2 dependency

---

## FAQ

**Can I play GTA VI on my Mac with this today?**
It boots, renders the 3D world natively on Metal (including optional native hardware ray tracing, MetalFX upscaling, and MetalFX Frame Generation), and runs at **18.0–18.9 FPS sustained** on Series S (**21–32 FPS** in mid/light scenes, or ~30–36+ FPS perceived with `VICTORY_METALFX_FG=1`) and **13.5–15.9 FPS sustained (up to 25.8 FPS peak)** on Series X with native RT on an M3 Max. It is an active research project — expect rough edges while optimization toward steady 30+ raw native FPS continues.

**Which Macs are supported?**
Any Apple Silicon Mac (M1 or newer) running macOS 15+. More GPU cores and unified memory directly improve frame times; M3 or newer is recommended for Apple9 shader tuning and hardware ray tracing.

**Is this an emulator?**
There is no custom CPU emulator. The game's x86-64 code runs via Rosetta 2 under Wine. MetalX provides high-level emulation (HLE) for Xbox console system libraries, recompiles RDNA2 GPU shaders, and executes rendering directly on Apple Metal.

**Where do I get the game files?**
From a copy you legally own and dumped yourself. We cannot help obtain game files, and issues or PRs sharing or linking them will be closed.

---

## Contributing

Contributions from people **and AI coding agents** are welcome. Read **[CONTRIBUTING.md](CONTRIBUTING.md)** for the full workflow, verification gates, performance-measurement standards, and open areas (including [docs/standalone-macos-launcher.md](docs/standalone-macos-launcher.md)).
- Read [docs/architecture.md](docs/architecture.md) and [docs/asset-policy.md](docs/asset-policy.md) before contributing.
- Never commit anything from the game. Run `cargo xtask install-hooks` so `cargo xtask policy` and the `ast-grep` gate run on every commit.
- Include exact verification commands and output in your PR.

## Legal

- MetalX is an independent research and interoperability project. It is **not affiliated with, endorsed or sponsored by** Rockstar Games, Take-Two Interactive, Microsoft or Apple. *Grand Theft Auto*, *Xbox* and *Metal* are trademarks of their respective owners, used here only to describe compatibility.
- The repository holds only original source code under open-source licences. There are no game binaries, assets, keys, SDK headers or proprietary DLLs. Apple's Metal Shader Converter and Game Porting Toolkit are obtained by each user from Apple under Apple's terms, and are not included.
- Use it only with software you legally own. We do not support piracy or DRM circumvention.

## Credits and licences

MetalX is licensed **GPL-3.0-or-later** (see [LICENSE](LICENSE)). `native/victorymetal` is **LGPL-2.1-or-later** (from dxmt and Wine, see `native/victorymetal/NOTICE.md`).

Built on the work of:
- **[Marvisak/VIctory](https://github.com/Marvisak/VIctory)**: the original loader, HLE runtime, D3D12 translator and RDNA2 shader recompiler.
- **[3Shain/dxmt](https://github.com/3Shain/dxmt)**: the `winemetal` layer that `victorymetal` is forked from.
- **[pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS)**: the masked-store patch, the hang-watchdog patch, and the Wine metadata and remap fixes (GPL-3.0).
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**, **[JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd)**, **[Zettrox/ztrx](https://github.com/Zettrox/ztrx)**: shader, descriptor, texture, DirectStorage and pipeline work.
- Design references (ideas only): xcl, TomBox, five-star-recomp, KosmicKrisp, MoltenVK, Mullion.

---

### 中文

完整中文说明见 **[README.zh-CN.md](README.zh-CN.md)**。
