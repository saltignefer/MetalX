<p align="center">
  <img src="docs/logo.png" alt="MetalX logo" width="180">
</p>

<h1 align="center">MetalX</h1>

<p align="center">
<b>在 Apple Silicon Mac 上运行 Xbox Series 版 Grand Theft Auto VI 的开源研究运行时：原生 Metal 3D 渲染后端、统一内存零拷贝、MetalFX 超分与插帧、原生硬件光线追踪。</b><br>
M1 · M2 · M3 · M4 · M5 &nbsp;|&nbsp; macOS 15+ &nbsp;|&nbsp; Rust · Wine · Metal · MetalFX · Metal Shader Converter
</p>

<p align="center">
<img alt="积极开发中" src="https://img.shields.io/badge/状态-积极开发中-orange">
<img alt="原生 Metal 3D 渲染" src="https://img.shields.io/badge/3D%20渲染-原生%20Metal-brightgreen">
<img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M1%2B-555555">
<img alt="原生 Metal 光追" src="https://img.shields.io/badge/光线追踪-原生%20Metal%20RT-blue">
<img alt="GPL-3.0-or-later" src="https://img.shields.io/badge/license-GPL--3.0--or--later-lightgrey">
</p>

<p align="center"><a href="README.md">English</a> · <b>简体中文</b></p>

> **请自备正版游戏。** 本仓库**不包含任何游戏文件、资源、密钥或专有 DLL**，以后也不会包含。它只能使用**你自己合法拥有、自行导出**的游戏副本运行，不提供下载、解密或解包，也不包含任何绕过 DRM 的内容。详见[法律声明](#法律声明)。

---

## 一句话说明

传统方案需要两层转译：D3D12.X → PC D3D12 → Apple D3DMetal → Metal，不得不把统一内存模拟成独立显存，每帧复制约 1.4 GB、比对约 7.5 GB，3D 场景上限被卡死在 **1–2 FPS**。

**MetalX 去掉了第二层转译**：渲染器直接调用 **Metal**，通过 `newBufferWithBytesNoCopy` + `MTLResidencySet` 将游戏内存**零拷贝**交给 GPU；着色器在进程内通过 **Apple Metal Shader Converter** 与 Direct MSL 路径编译并缓存到磁盘二进制 PSO 归档。

**当前进展（2026 年 12 月）：** 原生 Metal 完整 3D 渲染（`VICTORY_METAL=render`）已端到端跑通，支持计算/图形/Mesh/间接绘制、零拷贝 GPU 纹理反平铺、MetalFX 时域/空间超分与帧生成（`VICTORY_METALFX_FG=1`）、原生硬件光追（`VICTORY_RT=native`）以及原生 macOS 图形启动器。在 Apple M3 Max（关闭帧生成，0 冷 PSO 卡顿，0 GPU fault）上，Series S 配置达到 **18.0–18.9 FPS（轻场景最高 32.3 FPS）**，Series X 原生光追配置达到 **13.5–15.9 FPS（峰值 25.8 FPS）**；开启 MetalFX 帧生成后观感帧率最高可达约 2 倍。

---

## 实测性能与 FPS（Apple M3 Max）

测试环境：**Apple M3 Max（macOS 15+）**，无卡顿稳定 3D 窗口（300–366 帧，0 GPU fault，0 Swapouts，`cold_pso_flag=0`，除注明外均关闭帧生成 `VICTORY_METALFX_FG=0`）：

| 配置 / 路径 | 分辨率与特性 | 稳定 3D FPS（p50 / 均值） | 帧时间（p50 / 均值） | 峰值 / 分场景 p50 | GPU 占用 |
| --- | --- | --- | --- | --- | --- |
| **D3DMetal（旧两层路径）** | 拷贝+哈希模拟统一内存 | **~1–2 FPS** | ~500–1000 ms | — | 带宽受限 |
| **启动、菜单与加载（2D）** | 原生 Metal / Wine | **30 FPS**（游戏锁帧） | ~33 ms | 可设 `VICTORY_FRAME_INTERVAL_MS=0` 解锁 | — |
| **原生 Metal — Xbox Series S** | `720p → 1080p` MetalFX Temporal，关光追，关插帧，热 PSO（`r4k-ss-clean`） | **18.9 FPS** p50 / **18.0 FPS** 均值 | `53 ms` / `55.6 ms` | 轻：最高 **32.3 FPS** (`31 ms`)<br>中：**21.3–25.0 FPS** (`40–47 ms`)<br>重：**17.2–17.5 FPS** (`57–58 ms`) | `47.6 ms/f` |
| **原生 Metal — Xbox Series X（原生光追）** | `1440p`，原生 Metal 硬件光追（`VICTORY_RT=native`），关插帧，热 PSO（`r4k-b0-qos-ab` / `r4k-sh1a-remat-ab`） | **14.9–15.9 FPS** p50 / **13.5–14.1 FPS** 均值 | `63–67 ms` / `70.8–74.2 ms` | 2 秒峰值：**25.8 FPS** (`38.8 ms`)<br>轻：**24.4 FPS** (`41 ms`)<br>中：**16.9 FPS** (`59 ms`)<br>重：**14.1 FPS** (`71 ms`) | `59.6 ms/f` |

- **Series S 突破（`r4k-ss-clean`）：** 热 PSO 归档下（`held_ms=254 ms`，0 冷 PSO 卡顿，0 Swapouts），GPU 占用降至 **`47.6 ms/帧`**，原生 3D 达到 **18.9 FPS** 中位数 / **18.0 FPS** 均值（中场景 21–25 FPS，轻场景最高 32.3 FPS）。
- **Series X 原生光追优化进展：** 通过 14 项默认开启的运行时/GPU 优化、Apple Silicon P 核 QoS 调度、二进制 PSO 归档预热与 PGO 构建，帧时间从 `100.7 ms` 均值 / `89.5 ms` p50（`9.9–11.2 FPS`）降至 `70.8–74.2 ms` 均值 / `63–67 ms` p50（`13.5–15.9 FPS`，峰值 `25.8 FPS`），画质零损失。
- **异步计算重叠：** 开启 `VICTORY_METAL_ASYNC_COMPUTE_QUEUE=1` 可实现最高 **46%** 的计算/渲染重叠（隐藏 `4.8 ms/帧` GPU 时间）。
- **MetalFX 帧生成：** 开启 `VICTORY_METALFX_FG=1` 可调用 Apple 原生 `MTLFXFrameInterpolator` 与时域超分共享运动矢量，在真实帧之间插入生成帧（Series S 上观感约 30–36+ FPS，会自动将 `VICTORY_METAL_MAX_IN_FLIGHT` 限制为 `1`）。

---

## 在 macOS 上构建与运行

### 1. 环境准备
- Apple Silicon Mac（M1 及以上，光追与 Apple9 优化建议 M3+），**macOS 15+**，已安装 **Rosetta 2**。
- 带 `macdrv_functions` 的 macOS Wine（如 GameHub Wine-Proton 或 CrossOver）以及 Apple GPTK（用于 `scripts/run-mac.sh`）。
- 从 Apple 开发者网站安装 **Metal Shader Converter**（提供 `/usr/local/lib/libmetalirconverter.dylib`）。
- 安装 Rust（`rust-toolchain.toml` 锁定 `1.100.1`）与构建依赖：
  ```bash
  brew install zig llvm@22 lld@22
  rustup target add x86_64-pc-windows-gnullvm
  cargo install cargo-zigbuild
  ```

### 2. 构建 `victory.exe` 与 `victorymetal`
```bash
git clone https://github.com/saltignefer/MetalX.git
cd MetalX

export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked

# 构建并安装原生 Metal Wine unixlib（如未自动找到可指定 WINE_ROOT）
WINE_ROOT="/path/to/your/wine" native/victorymetal/build.sh --install
```

### 3. 方式 A：使用 macOS 图形启动器
```bash
mkdir -p ~/metalx-apps
launcher/macos/package.sh ~/metalx-apps
open ~/metalx-apps/"MetalVI Launcher.app"
```

### 4. 方式 B：命令行运行

在仓库**外部**创建运行目录（如 `~/metalvi-runtime`）并创建 `victory.toml`：
```toml
[paths]
game_dir = 'Z:\Users\<you>\path\to\your\game_dump'
cache_dir = 'Z:\Users\<you>\metalvi-runtime\cache'
data_dir = 'Z:\Users\<you>\metalvi-runtime\data'
test_titles = []
```

**预热 Metal 着色器与 PSO 归档：**
```bash
cd ~/metalvi-runtime
VICTORY_METAL=render VICTORY_METAL_ARCHIVE=1 VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  warm --metal --jobs 6 2>&1 | tee warm.log
```

**启动 Series S（MetalFX Temporal，可设 `VICTORY_METALFX_FG=1` 开启插帧）：**
```bash
cd ~/metalvi-runtime
VICTORY_METAL=render VICTORY_METAL_NATIVE=1 VICTORY_METAL_ARCHIVE=1 VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=temporal VICTORY_METALFX_FG=0 VICTORY_RT=log VICTORY_NATIVE_1440P=0 \
VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 VICTORY_NO_HANG_WATCHDOG=1 WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-s 'Z:\Users\<you>\path\to\your\game_dump\game_scarlett_master.exe' 2>&1 | tee run-ss.log
```

**启动 Series X（原生 Metal 硬件光追，1440p，建议 M3+）：**
```bash
cd ~/metalvi-runtime
VICTORY_METAL=render VICTORY_METAL_NATIVE=1 VICTORY_METAL_ARCHIVE=1 VICTORY_METAL_COMPILE_SPLASH_GATE=1 \
VICTORY_METALFX=off VICTORY_METALFX_FG=0 VICTORY_RT=native VICTORY_METAL_NATIVE_RT=1 VICTORY_RT_LIFT=1 \
VICTORY_METAL_RT_FAST_AS=1 VICTORY_NATIVE_1440P=1 VICTORY_MSC_GPU_FAMILY=apple9 VICTORY_MSC_DEPLOY_TARGET=15.0 \
VICTORY_NO_HANG_WATCHDOG=1 WINEMSYNC=1 \
/path/to/MetalX/scripts/run-mac.sh /path/to/MetalX/target/x86_64-pc-windows-gnullvm/release/victory.exe \
  run --execute --console series-x 'Z:\Users\<you>\path\to\your\game_dump\game_scarlett_master.exe' 2>&1 | tee run-sx-rt.log
```

完整开关列表、MetalFX 细节、音频补丁与架构图详见英文 **[README.md](README.md)**。

---

## 法律声明

- MetalX 是独立的开源研究与互操作项目，与 Rockstar Games、Take-Two Interactive、Microsoft 或 Apple **没有任何关联、认可或赞助关系**。
- 仓库仅包含开源许可证下的原创源码，不包含任何游戏二进制、资源、密钥、SDK 头文件或专有 DLL。
- 仅限用于你合法拥有的正版软件；不支持盗版或绕过 DRM。
- 许可证：**GPL-3.0-or-later**（见 [LICENSE](LICENSE)）；`native/victorymetal` 为 **LGPL-2.1-or-later**（源自 dxmt 与 Wine）。
