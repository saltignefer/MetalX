<p align="center">
  <img src="docs/logo.png" alt="MetalX logo" width="170">
</p>

<h1 align="center">MetalX</h1>

<p align="center">
<b>在 Apple Silicon Mac 上运行 Xbox Series X|S D3D12.X / GDK 游戏的开源原生 Metal 运行时：统一内存零拷贝、MetalFX 超分与插帧、原生硬件光线追踪。</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+（实测于 macOS 27.3） &nbsp;|&nbsp; Rust · Wine · Metal · MetalFX · Metal Shader Converter
</p>

<p align="center">
<img alt="积极开发中" src="https://img.shields.io/badge/状态-积极开发中-orange">
<img alt="原生 Metal 3D" src="https://img.shields.io/badge/3D-原生%20Metal-22c55e">
<img alt="原生 Metal 光追" src="https://img.shields.io/badge/光线追踪-原生%20Metal%20RT-9333ea">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M5-555555">
<img alt="GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b> · <a href="CONTRIBUTING.md">Contributing</a></p>

> **请自备正版游戏。** 本仓库**不包含任何游戏文件、资源、密钥或专有 DLL**，仅用于你自己合法拥有并导出的副本。

---

## 实测性能（Apple M3 Max）

<p align="center">
  <img src="docs/img/perf-fps.svg" alt="MetalX 3D Performance on Apple M3 Max" width="100%">
</p>

- **Xbox Series S**（`720p → 1080p` MetalFX Temporal，关光追/关插帧，`r4k-ss-tbdr-ab-r2` / `r4k-ss-async-ab`）：稳定 **21.7 FPS** p50 / **19.4 FPS** 均值（`46 / 51.6 ms`，GPU `41.4–43.0 ms/帧`，异步计算重叠 `49%`；长对照 `18.9 / 18.0 FPS`）；轻场景最高 **32.3 FPS**，中场景 **22.2–24.4 FPS**；开启 `VICTORY_METALFX_FG=1` 观感可达 **~30–36+ FPS**。
- **Xbox Series X 原生光追**（`1440p`，`VICTORY_RT=native`，关插帧）：`XBOX_DECODE=0` 时稳定 **14.9–15.9 FPS** p50 / **13.5–14.1 FPS** 均值（峰值 **25.8 FPS**，GPU `59.6 ms/帧`）；开启完整主机 BVH 解码（`XBOX_DECODE=1`）时为 **11.1 p50 / 9.3 均值**（`0` GPU 故障，`0` swapouts）。

## 为什么直接走 Metal？

<p align="center">
  <img src="docs/img/why-direct-metal.svg" alt="Why Direct Metal" width="100%">
</p>

## 快速开始（macOS）

准备：Apple Silicon Mac（macOS 15+，已在 macOS 27.3 实测；光追与 Apple9 建议 M3+）、Rosetta 2、带 `macdrv_functions` 的 Wine（CrossOver / GameHub）、Apple Metal Shader Converter（`/usr/local/lib/libmetalirconverter.dylib`）以及仓库外部的游戏副本。

```bash
brew install zig llvm@22 lld@22
rustup target add x86_64-pc-windows-gnullvm
cargo install cargo-zigbuild

git clone https://github.com/saltignefer/MetalX.git && cd MetalX
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked
WINE_ROOT="/path/to/your/wine" native/victorymetal/build.sh --install
```

**图形启动器：** `mkdir -p ~/metalx-apps && launcher/macos/package.sh ~/metalx-apps`（制作独立 `.dmg` 发布包详见 [docs/standalone-macos-launcher.md](docs/standalone-macos-launcher.md)）。

**命令行预热与启动（Series S）：**
```bash
cd ~/metalvi-runtime
VICTORY_METAL=render VICTORY_METAL_ARCHIVE=1 VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal --jobs 6 2>&1 | tee warm.log

VICTORY_METAL=render VICTORY_METAL_NATIVE=1 VICTORY_METAL_ARCHIVE=1 VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=temporal VICTORY_METALFX_FG=0 VICTORY_RT=log VICTORY_NATIVE_1440P=0 \
VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 VICTORY_NO_HANG_WATCHDOG=1 WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-s 'Z:\Users\<you>\path\to\game\game_scarlett_master.exe' 2>&1 | tee run-ss.log
```

Series X 原生光追命令、完整开关列表与音频补丁详见 **[README.md](README.md)**。

## 架构与路线图

<p align="center">
  <img src="docs/img/architecture.svg" alt="Inside MetalX architecture" width="100%">
</p>

<p align="center">
  <img src="docs/img/roadmap.svg" alt="MetalX Roadmap" width="100%">
</p>

## 法律与许可

- MetalX 是独立开源研究项目，与任何游戏开发商/发行商、Microsoft 或 Apple 无关；所有商标归各自所有者所有；不含任何游戏资源、密钥或专有二进制。
- 许可证：**GPL-3.0-or-later**（[LICENSE](LICENSE)）；`native/victorymetal` 为 **LGPL-2.1-or-later**。
