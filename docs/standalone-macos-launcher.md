# Standalone macOS Launcher — Implementation & Release Guide

This document is an actionable specification for turning `launcher/macos/` into a self-contained **GitHub Release** app bundle (`MetalX Launcher.app` / `.dmg`) that end users on Apple Silicon Macs can download, point at their Wine install, Apple Metal Shader Converter, and game dump, and run (**Warm → Play**) without cloning the repository or recreating a developer's `~/metalvi-runtime/` layout.

---

## 1. Current blockers (why it is not plug-and-play yet)

Verified against `launcher/macos/src/runtime.rs`, `launcher/macos/src/profile.rs`, `launcher/macos/package.sh`, and `native/victorymetal/build.sh`:

1. **`Kind::Play` depends on an external `run-worker.sh` script** (`runtime.rs`: `Paths::check` requires `self.runtime.join("run-worker.sh")`, and `Paths::command_in(Kind::Play, ..)` spawns it directly). That script lives outside this repository.
   - Note: **`Kind::Warm` already launches `wine victory.exe warm --metal` directly** via `self.warm_wine_in("wine", vars)`, without `run-worker.sh`, except `Paths::check(Kind::Warm)` still checks `self.runtime.join("bin/gpu-status")`.
2. **Engine and bridge binaries are not bundled inside `.app`:** `launcher/macos/package.sh` currently bundles only `Contents/MacOS/metalvi-launcher` and `Contents/Resources/compile_dmsl_air.py`. `discover_victory` and `discover_bridge` look under `~/metalvi-runtime/cargo-target-msvc/<wave-build>/victory.exe` and `~/metalvi-runtime/perf-evidence/.../stage`.
3. **Apple Metal Shader Converter cannot be redistributed:** `victorymetal.so` and `victorymetal-daemon` link against `@rpath/libvictorymsc.dylib`, which `native/victorymetal/build.sh` creates by copying `/usr/local/lib/libmetalirconverter.dylib` (Apple's Metal Shader Converter), rewriting its install name (`install_name_tool -id @rpath/libvictorymsc.dylib`), and ad-hoc signing it. We **must not** ship `libmetalirconverter.dylib` or `libvictorymsc.dylib` in git or in GitHub Releases.
4. **Profiles & build list are behind current defaults:** `launcher/macos/src/profile.rs` still exposes Wave 6/7 profiles (`SeriesSWave7`, `SeriesXRt`, `SeriesSWave6`), and `VICTORY_BUILDS` lists Wave 6–9 directory names.
5. **Wine ABI / library lookup:** `victorymetal.so` links against `$WINE/lib/wine/x86_64-unix/winemac.so` and `ntdll.so`. A bundled `victorymetal.so` must resolve those via `@rpath` / `DYLD_FALLBACK_LIBRARY_PATH` (not hardcoded build-machine absolute paths) and document tested Wine/CrossOver versions.

---

## 2. Hard rules & licensing boundaries

- **Never commit binaries to git** (`docs/asset-policy.md`, enforced by `cargo xtask policy`). Publish release archives (`.dmg` or `.zip`) **only** to **GitHub Releases**.
- **Allowed inside the GitHub Release `.app` bundle:**
  - `Contents/MacOS/metalx-launcher` (or `metalvi-launcher`, arm64 Mach-O, GPL-3.0-or-later)
  - `Contents/Resources/compile_dmsl_air.py`
  - `Contents/Resources/runtime/victory.exe` (x86_64 Windows PE, GPL-3.0-or-later)
  - `Contents/Resources/runtime/bridge/x86_64-windows/victorymetal.dll` (x86_64 Windows PE, LGPL-2.1-or-later)
  - `Contents/Resources/runtime/bridge/x86_64-unix/victorymetal.so` (x86_64 Mach-O, LGPL-2.1-or-later)
  - `Contents/Resources/runtime/bridge/x86_64-unix/victorymetal-daemon` (arm64 Mach-O, LGPL-2.1-or-later)
  - `Contents/Resources/LICENSES/` (`LICENSE`, `native/victorymetal/LICENSE.dxmt`, `native/victorymetal/NOTICE.md`)
- **Forbidden inside git or any Release bundle:**
  - `libmetalirconverter.dylib` / `libvictorymsc.dylib` (Apple proprietary)
  - Apple GPTK / `D3DMetal` / `libd3dshared.dylib`
  - Any Wine/CrossOver binaries (unless packaged under their own license separately)
  - Any game files, saves, shaders, or PSO caches

---

## 3. Target standalone architecture

```text
MetalX Launcher.app/                     (read-only, signed)
└── Contents/
    ├── Info.plist
    ├── MacOS/metalvi-launcher           (arm64)
    └── Resources/
        ├── compile_dmsl_air.py
        ├── LICENSES/
        └── runtime/
            ├── victory.exe              (x86_64 PE)
            └── bridge/
                ├── x86_64-windows/victorymetal.dll
                └── x86_64-unix/
                    ├── victorymetal.so          (x86_64 Mach-O)
                    └── victorymetal-daemon      (arm64 Mach-O)

~/Library/Application Support/MetalX/    (user-writable runtime root; override via METALVI_RUNTIME_DIR)
├── settings.json
├── bridge/                              (materialized from app Resources + user's Apple MSC)
│   ├── x86_64-windows/victorymetal.dll  (symlink or copy from .app)
│   └── x86_64-unix/
│       ├── victorymetal.so              (symlink or copy from .app)
│       ├── victorymetal-daemon          (symlink or copy from .app)
│       └── libvictorymsc.dylib          (copied from /usr/local/lib/libmetalirconverter.dylib,
│                                         install_name_tool -id @rpath/libvictorymsc.dylib,
│                                         codesign -f -s -)
├── prefix/                              (dedicated win64 Wine prefix for Play & Warm)
├── cache/<profile>-<switch_hash>-<bridge_fp>/
├── data/                                (XGameSave containers & saves)
└── logs/
```

> **Why a writable `bridge/` directory outside `.app`?**
> Modifying files inside `/Applications/MetalX Launcher.app` at runtime breaks macOS code signatures and fails when `/Applications` is read-only. Materializing `libvictorymsc.dylib` next to symlinked/copied `victorymetal.so` and `victorymetal-daemon` under `~/Library/Application Support/MetalX/bridge/x86_64-unix/` keeps `.app` immutable while letting `@loader_path` resolve `libvictorymsc.dylib` cleanly.

---

## 4. Step-by-step implementation tasks

### Step 1 — Direct `Kind::Play` launch (remove `run-worker.sh` & `bin/gpu-status` hard requirements)

Files to change: `launcher/macos/src/runtime.rs`, `launcher/macos/src/jobs.rs`.

1. **Unify Wine invocation for Play and Warm:**
   - Reuse the direct Wine command builder (`warm_wine_in` → generalize into `wine_command_in(bin, prefix, bridge, vars)`) so `Kind::Play` spawns `<wine>/bin/wine <victory.exe> run --execute --console <profile.console> <game_exe_win>` directly.
   - Set the exact Wine & Metal environment variables required for standalone execution:
     - `WINEARCH=win64`, `WINEPREFIX=<runtime>/prefix` (separate from or shared safely with warm prefix, never inside a repo)
     - `WINEMSYNC=1`, `ROSETTA_ADVERTISE_AVX=1`, `WINEDEBUG=-all`
     - `WINEDLLPATH=<bridge>:<wine>/lib/wine`
     - `DYLD_FALLBACK_LIBRARY_PATH=<bridge>/x86_64-unix:<wine>/lib:<wine>/lib/wine/x86_64-unix`
     - `VICTORY_CACHE_DIR=<Z:path to cache()>`, `VICTORY_DATA_DIR=<Z:path to data>`
     - `VICTORY_METAL=render`, `VICTORY_METAL_NATIVE=1`, `VICTORY_METAL_ARCHIVE=1`, `VICTORY_METAL_COMPILE_SPLASH_GATE=1`
     - `VICTORY_NO_HANG_WATCHDOG=1`, `VICTORY_WINDOW_SIZE=<profile.window>`
     - Profile switches (`profile.switches()`), `usable_extra_env()`, and `play_env` overrides (MetalFX mode, FG toggle, audio mute, resolution).
2. **Keep developer `run-worker.sh` mode optional (or drop it):**
   - If `self.runtime.join("run-worker.sh")` exists and a developer explicitly opts in (`METALVI_USE_RUN_WORKER=1`), keep it working; otherwise default to direct Wine execution.
3. **Remove mandatory `bin/gpu-status` check in `Paths::check(Kind::Warm)`:**
   - Replace with a lightweight in-process / optional check (or pure `ioreg`/`sysctl` helper in Rust, matching `scripts/macos/gpu-status.py`) so `Warm` works without any external `~/metalvi-runtime/bin/gpu-status` binary.
4. **Keep the single-instance Play lock (`lock_play_stage`)** inside the runtime root (`<runtime>/play.lock`), without requiring `~/metalvi-runtime/.gpu-worker.lock` to exist beforehand.

### Step 2 — Bundle discovery & runtime root defaults

Files to change: `launcher/macos/src/runtime.rs`, `launcher/macos/src/pages/runners.rs`, `launcher/macos/src/pages/settings.rs`.

1. **Default runtime root:**
   - Check `METALVI_RUNTIME_DIR` first; else if `~/metalvi-runtime` already exists (existing dev setup), use it; otherwise default to `~/Library/Application Support/MetalX` (creating directories on demand).
2. **Discover bundled `victory.exe` and `bridge/` inside `.app`:**
   - Resolve `std::env::current_exe()` → `../Resources/runtime/`.
   - In `discover_victory` and `victory_builds`: include the bundled `Contents/Resources/runtime/victory.exe` as the default **"Bundled"** runner (first candidate when no custom runner is selected), while still allowing users to pick custom `victory.exe` builds in Settings.
   - Ensure `victory.exe` has `+x` or drop the `run-worker.sh`-only `executable(&self.victory)` requirement when launching via direct `wine victory.exe`.
3. **Expand Wine auto-detection (`discover_wine` & `wine_candidates`):**
   - Check in order:
     1. `<runtime>/wine-audio-stage` (patched CoreAudio Wine, if present)
     2. `/Applications/CrossOver Preview.app/Contents/SharedSupport/CrossOver`
     3. `/Applications/CrossOver.app/Contents/SharedSupport/CrossOver`
     4. `~/Library/Application Support/com.gamemac.www/wine-engine/containers/wine_installations/*` (GameHub Wine-Proton)
   - Validate that `bin/wine`, `bin/wineserver`, `lib/wine/x86_64-unix/winemac.so`, and `lib/wine/x86_64-unix/ntdll.so` exist.

### Step 3 — Automatic Apple Metal Shader Converter (`libvictorymsc.dylib`) provisioning

Files to add/change: new module `launcher/macos/src/msc.rs`, wired into `runtime.rs` and the onboarding/preflight UI (`pages/game.rs`, `pages/settings.rs`).

1. **Locate Apple MSC on the user's Mac:**
   - Check `/usr/local/lib/libmetalirconverter.dylib` (and optional custom path override in Settings).
   - If missing, surface a clear setup checklist item in the UI with a direct link to Apple Developer Downloads (*Metal Shader Converter*) and a "Recheck" button.
2. **Materialize the writable bridge stage (`<runtime>/bridge/`):**
   - Symlink (or copy when across volumes) `victorymetal.dll`, `victorymetal.so`, and `victorymetal-daemon` from `Contents/Resources/runtime/bridge/` into `<runtime>/bridge/`.
   - Compare `(size, mtime)` or SHA-256 of `/usr/local/lib/libmetalirconverter.dylib` against a stamp file `<runtime>/bridge/x86_64-unix/.msc.stamp`.
   - When missing or stale:
     1. Copy `/usr/local/lib/libmetalirconverter.dylib` → temp file in `<runtime>/bridge/x86_64-unix/`.
     2. `chmod u+w <tmp>`.
     3. Run `/usr/bin/install_name_tool -id @rpath/libvictorymsc.dylib <tmp>`.
     4. Run `/usr/bin/codesign --force --sign - <tmp>`.
     5. Atomically rename `<tmp>` → `<runtime>/bridge/x86_64-unix/libvictorymsc.dylib` and write `.msc.stamp`.
   - Note: `install_name_tool` requires Xcode Command Line Tools (`xcode-select --install`); if absent, show an actionable UI error telling the user to run `xcode-select --install`.

### Step 4 — Verify `victorymetal.so` dynamic library portability

Files to check/change: `native/victorymetal/build.sh`.

1. Inspect linked paths on macOS after building `victorymetal.so`:
   ```bash
   otool -L native/victorymetal/build/victorymetal.so
   otool -L native/victorymetal/build/victorymetal-daemon
   ```
2. Ensure **zero** build-machine absolute paths (e.g. `/Users/.../winemac.so` or `/Applications/CrossOver.../ntdll.so`) remain in `LC_LOAD_DYLIB` entries:
   - Rewrite any absolute `winemac.so` / `ntdll.so` install names via `install_name_tool -change` to `@rpath/winemac.so` / `@rpath/ntdll.so` (or plain basename resolved via `DYLD_FALLBACK_LIBRARY_PATH`), then re-sign `victorymetal.so` (`codesign -f -s -`).
   - Verify `victorymetal-daemon` only depends on `@rpath/libvictorymsc.dylib` + system frameworks + `/usr/lib/libsqlite3.dylib`.

### Step 5 — Update launcher profiles & defaults

Files to change: `launcher/macos/src/profile.rs`.

1. Keep existing `ProfileId` slugs backward-compatible if needed, and add/update recommended presets matching current defaults on `main`:
   - **Series S (Recommended — MetalFX Temporal, 720p→1080p):** `VICTORY_CONSOLE=series-s`, `VICTORY_METALFX=temporal`, `VICTORY_METALFX_FG=0` (user toggleable in UI), `VICTORY_RT=log`, `VICTORY_NATIVE_1440P=0`, `VICTORY_MSC_GPU_FAMILY=apple9` (only on M3+/macOS 15+, auto-omitted on M1/M2 so M1/M2 Macs are not blocked by `profile.needs_apple9()`!).
   - **Series X — Native Ray Tracing (1440p, M3+):** `VICTORY_CONSOLE=series-x`, `VICTORY_METALFX=off`, `VICTORY_METALFX_FG=0`, `VICTORY_RT=native`, `VICTORY_METAL_NATIVE_RT=1`, `VICTORY_RT_LIFT=1`, `VICTORY_METAL_RT_FAST_AS=1`, `VICTORY_NATIVE_1440P=1`, `VICTORY_MSC_GPU_FAMILY=apple9`.
2. Ensure M1/M2 Macs have a first-class non-`apple9` profile (or dynamically strip `VICTORY_MSC_GPU_FAMILY=apple9` when `!host::apple9()`), keeping cache key isolation intact.

### Step 6 — Packaging script & GitHub Release workflow

Files to change: `launcher/macos/package.sh` (add `--standalone` / release mode).

Run on an Apple Silicon Mac (macOS 15+):

```bash
# 1. Build victory.exe
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked

# 2. Build victorymetal (dll + x86_64 so + arm64 daemon)
WINE_ROOT="/path/to/wine" native/victorymetal/build.sh
# Verify otool -L has no hardcoded user paths!

# 3. Package standalone .app into a directory outside the repository
mkdir -p ~/metalx-release
launcher/macos/package.sh --standalone \
  --victory target/x86_64-pc-windows-gnullvm/release/victory.exe \
  --bridge native/victorymetal/build/wine-stage \
  ~/metalx-release

# 4. Verify bundle contents (MUST NOT contain libvictorymsc.dylib or libmetalirconverter.dylib)
! find ~/metalx-release/"MetalX Launcher.app" -name '*msc*' -o -name '*metalirconverter*' | grep .

# 5. Create distributable DMG or ZIP + SHA256SUMS
hdiutil create -volname "MetalX Launcher" \
  -srcfolder ~/metalx-release/"MetalX Launcher.app" \
  -ov -format UDZO ~/metalx-release/MetalX-Launcher-macos-arm64.dmg
shasum -a 256 ~/metalx-release/MetalX-Launcher-macos-arm64.dmg > ~/metalx-release/SHA256SUMS.txt
```

Publish `MetalX-Launcher-macos-arm64.dmg` + `SHA256SUMS.txt` via **GitHub Releases** (`gh release create`), noting in the release description:
- Signed ad-hoc (unsigned by Apple Developer ID unless notarized) — users may need `xattr -dr com.apple.quarantine "/Applications/MetalX Launcher.app"` or Right-click → Open.
- Required external installs: Rosetta 2, Wine (CrossOver or GameHub Wine-Proton), Apple Metal Shader Converter (`/usr/local/lib/libmetalirconverter.dylib`), Xcode CLT (`xcode-select --install`), and user's own game dump.

---

## 5. Verification checklist (acceptance criteria)

An agent implementing this spec is done only when **all** checks below pass on a clean Apple Silicon macOS user account (or with `HOME=$(mktemp -d)` and **no** `~/metalvi-runtime`, **no** `~/IdeaProjects/MetalVI`):

1. **Repo & policy checks:**
   - `cargo test --manifest-path launcher/macos/Cargo.toml --locked` passes (including unit tests for bundled path discovery, MSC materialization, direct `Kind::Play` command env, and M1/M2 non-`apple9` fallback).
   - `cargo xtask policy` passes with 0 violations.
   - `python3 -B scripts/lint/ast_grep_gate.py` passes with 0 errors.
2. **Bundle hygiene:**
   - `codesign --verify --deep --strict "<app>"` succeeds.
   - `otool -L` on `victorymetal.so` and `victorymetal-daemon` shows zero `/Users/...` or build-host paths.
   - Neither `libmetalirconverter.dylib` nor `libvictorymsc.dylib` exists inside `.app`.
   - `LICENSES/` contains `LICENSE`, `LICENSE.dxmt`, and `NOTICE.md`.
3. **Clean-user end-to-end smoke test:**
   - Launch `.app` with a fresh `HOME` containing only Wine + `/usr/local/lib/libmetalirconverter.dylib` + game dump.
   - App starts with zero crashes, detects Wine & Apple MSC, materializes `<runtime>/bridge/x86_64-unix/libvictorymsc.dylib`, lets user pick the game directory, completes **Warm**, and launches **Play** into 3D with `0` GPU faults.
   - When `/usr/local/lib/libmetalirconverter.dylib` is hidden/absent, UI shows an actionable setup message instead of failing silently.
