<p align="center">
  <img src="docs/logo.png" alt="MetalX logo" width="170">
</p>

<h1 align="center">MetalX</h1>

<p align="center">
<b>Open-source native Metal runtime for running the Xbox Series build of Grand Theft Auto VI on Apple Silicon Macs — zero-copy unified memory, MetalFX upscaling &amp; frame generation, and native hardware ray tracing.</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Wine · Metal · MetalFX · Metal Shader Converter
</p>

<p align="center">
<img alt="Status: active development" src="https://img.shields.io/badge/status-active%20development-orange">
<img alt="Native Metal 3D" src="https://img.shields.io/badge/3D-native%20Metal-22c55e">
<img alt="Native Metal RT" src="https://img.shields.io/badge/ray%20tracing-native%20Metal%20RT-9333ea">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M5-555555">
<img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="CONTRIBUTING.md">Contributing</a></p>

> **Bring your own game.** MetalX contains **no game files, assets, keys, or proprietary DLLs**, and never will. It runs only from a copy you legally own and dumped yourself. See [Legal](#legal).

---

## Performance (Apple M3 Max)

<p align="center">
  <img src="docs/img/perf-fps.svg" alt="MetalX 3D Performance on Apple M3 Max" width="100%">
</p>

<details>
<summary><b>Full measured breakdown (Series S &amp; Series X Native RT)</b></summary>

| Profile | Setup | Sustained 3D (p50 / Mean) | Scenes (p50) | GPU Busy |
| --- | --- | --- | --- | --- |
| **Series S** (`r4k-ss-clean`) | `720p → 1080p` MetalFX Temporal, RT off, FG off | **18.9 / 18.0 FPS** (`53 / 55.6 ms`) | Light **32.3** · Mid **21.3–25.0** · Heavy **17.2–17.5 FPS** | `47.6 ms/f` |
| **Series X RT** (`r4k-b0-qos-ab` / `r4k-sh1a-remat-ab`) | `1440p`, Hardware RT (`VICTORY_RT=native`), FG off | **14.9–15.9 / 13.5–14.1 FPS** (`63–67 / 70.8–74.2 ms`) | Peak 2s **25.8** · Light **24.4** · Mid **16.9** · Heavy **14.1 FPS** | `59.6 ms/f` |
| **D3DMetal (legacy)** | Copy + hash UMA emulation | **~1–2 FPS** (`500–1000 ms`) | — | Copy-bound |

</details>

---

## Why Direct Metal?

<p align="center">
  <img src="docs/img/why-direct-metal.svg" alt="Typical 2-layer stack vs MetalX direct Metal zero-copy path" width="100%">
</p>

---

## Quick Start (macOS)

**Prerequisites:** Apple Silicon Mac (**macOS 15+**, M3+ recommended for Apple9 & Hardware RT), **Rosetta 2**, a Wine build with `macdrv_functions` (CrossOver or GameHub Wine-Proton), **Apple Metal Shader Converter** (`/usr/local/lib/libmetalirconverter.dylib`), and your own game dump stored **outside** this repo.

```bash
# 1. Install build tools (Rust 1.100.1 is pinned in rust-toolchain.toml)
brew install zig llvm@22 lld@22
rustup target add x86_64-pc-windows-gnullvm
cargo install cargo-zigbuild

# 2. Clone & build victory.exe + native Metal Wine unixlib
git clone https://github.com/saltignefer/MetalX.git && cd MetalX
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked
WINE_ROOT="/path/to/your/wine" native/victorymetal/build.sh --install
```

### Option A — macOS GUI Launcher
```bash
mkdir -p ~/metalx-apps
launcher/macos/package.sh ~/metalx-apps
open ~/metalx-apps/"MetalVI Launcher.app"
```
> Want to package a standalone plug-and-play `.dmg` release? See [docs/standalone-macos-launcher.md](docs/standalone-macos-launcher.md).

### Option B — Command Line (`scripts/run-mac.sh`)

Create `~/metalvi-runtime/victory.toml` (outside the repo, from `victory.example.toml`) pointing `game_dir`, `cache_dir`, and `data_dir` at your folders, then warm shaders once and launch:

```bash
cd ~/metalvi-runtime

# Warm shaders & binary PSO archive (omit VICTORY_MSC_GPU_FAMILY=apple9 on M1/M2)
VICTORY_METAL=render VICTORY_METAL_ARCHIVE=1 VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal --jobs 6 2>&1 | tee warm.log

# Launch — Xbox Series S (720p → 1080p MetalFX Temporal; set VICTORY_METALFX_FG=1 for Frame Gen)
VICTORY_METAL=render VICTORY_METAL_NATIVE=1 VICTORY_METAL_ARCHIVE=1 VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=temporal VICTORY_METALFX_FG=0 VICTORY_RT=log VICTORY_NATIVE_1440P=0 \
VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 VICTORY_NO_HANG_WATCHDOG=1 WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-s 'Z:\Users\<you>\path\to\game\game_scarlett_master.exe' 2>&1 | tee run-ss.log
```

<details>
<summary><b>Series X Native RT launch command, MetalFX / FG switches, CoreAudio patch &amp; keyboard controls</b></summary>

#### Launch — Xbox Series X + Native Metal Hardware RT (`1440p`, M3+ recommended)
```bash
cd ~/metalvi-runtime
VICTORY_METAL=render VICTORY_METAL_NATIVE=1 VICTORY_METAL_ARCHIVE=1 VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=off VICTORY_METALFX_FG=0 VICTORY_RT=native VICTORY_METAL_NATIVE_RT=1 VICTORY_RT_LIFT=1 \
VICTORY_METAL_RT_FAST_AS=1 VICTORY_NATIVE_1440P=1 VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 \
VICTORY_NO_HANG_WATCHDOG=1 WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x 'Z:\Users\<you>\path\to\game\game_scarlett_master.exe' 2>&1 | tee run-sx-rt.log
```
*(Always pipe through `2>&1 | tee` under Wine; `>` drops console output.)*

#### Key Environment Switches
| Variable | Effect |
| --- | --- |
| `VICTORY_METAL` | `render` (full native Metal 3D), `compute`, or unset (D3DMetal) |
| `VICTORY_METAL_NATIVE` / `_ARCHIVE` / `_COMPILE_SPLASH_GATE` | `1` for native present, binary PSO archive, and ~254 ms warm splash hold |
| `VICTORY_METALFX` | `temporal` (default, `MTLFXTemporalScaler`), `spatial`, or `off` |
| `VICTORY_METALFX_FG` | `1` to enable `MTLFXFrameInterpolator` (caps `MAX_IN_FLIGHT=1` automatically; `0` for raw benchmarks) |
| `VICTORY_METALFX_SHARPEN` / `_OUTPUT` | `0.0`–`1.0` contrast-adaptive sharpening / `rgba16` intermediate output |
| `VICTORY_RT` + `VICTORY_METAL_NATIVE_RT` + `VICTORY_RT_LIFT` | `native` + `1` + `1` enables native Metal BLAS/TLAS hardware ray tracing |
| `VICTORY_METAL_ASYNC_COMPUTE_QUEUE` | `1` to overlap async compute with render (up to 46% overlap) |
| `VICTORY_NATIVE_1440P` / `VICTORY_MSC_GPU_FAMILY` | `1` for 1440p (Series X) / `apple9` for M3+ |
| `VICTORY_FRAME_INTERVAL_MS` | `0` to unlock the title's built-in 30 FPS cap |
| `VICTORY_NO_HANG_WATCHDOG` / `VICTORY_AUDIO_MUTE` | `1` to disable title watchdog / mute audio |

#### macOS CoreAudio Patch
If your Wine build hits `AUDCLNT_E_BUFFER_TOO_LARGE` on 44.1 kHz output devices:
```bash
patch -d "$WINE_SOURCE" -p1 < scripts/macos/wine-coreaudio.patch.txt
scripts/macos/stage-wine-coreaudio.sh "$WINE_ROOT" "$PATCHED_WINECOREAUDIO" "$WINE_STAGE"
export WINE_ROOT="$WINE_STAGE"
```

#### Keyboard Controls
`Enter`/`Space`: A · `Backspace`: B · `WASD`: Left stick · `IJKL`: Right stick · `Arrows`: D-pad · `Q`/`E`: LB/RB · `LShift`/`RShift`: LT/RT · `Esc`: Menu

</details>

---

## Architecture & Roadmap

<p align="center">
  <img src="docs/img/architecture.svg" alt="Inside MetalX architecture" width="100%">
</p>

<p align="center">
  <img src="docs/img/roadmap.svg" alt="MetalX Roadmap and Status" width="100%">
</p>

See [docs/architecture.md](docs/architecture.md) for the crate map, guest buffer wrapping, and import resolution details.

---

## FAQ

- **Is it playable today?** It boots and renders 3D natively on Metal at **18.0–18.9 FPS sustained** on Series S (**21–32 FPS** in mid/light scenes; ~30–36+ FPS perceived with `VICTORY_METALFX_FG=1`) and **13.5–15.9 FPS** on Series X with Native RT on M3 Max. Active work continues toward steady 30+ raw native FPS.
- **Which Macs work?** Any Apple Silicon Mac (M1–M5) on macOS 15+. M3+ is recommended for Apple9 shaders and hardware ray tracing.
- **Where do I get the game?** From your own legally owned dump. Issues/PRs requesting or linking game files will be closed.

## Contributing, Legal & Credits

- **Contributing:** People and AI coding agents welcome — read **[CONTRIBUTING.md](CONTRIBUTING.md)** and [docs/asset-policy.md](docs/asset-policy.md) (`cargo xtask install-hooks` before committing).
- **Legal:** Independent research project; **not affiliated with or endorsed by** Rockstar Games, Take-Two Interactive, Microsoft, or Apple. No game files, keys, or proprietary Apple/Wine binaries are included.
- **Licenses:** **GPL-3.0-or-later** ([LICENSE](LICENSE)); `native/victorymetal` is **LGPL-2.1-or-later** (`native/victorymetal/NOTICE.md`).
- **Credits:** Built on [Marvisak/VIctory](https://github.com/Marvisak/VIctory), [3Shain/dxmt](https://github.com/3Shain/dxmt), [pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS), [fxceless/victory-fork](https://github.com/fxceless/victory-fork), [JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd), and [Zettrox/ztrx](https://github.com/Zettrox/ztrx).
