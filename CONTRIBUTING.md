# Contributing to MetalX

Contributions from both **human engineers and AI coding agents** are welcome. The codebase is structured so most changes — shader lowering, Metal state mapping, concurrency models, static rules, launcher improvements, and unit tests — can be built and verified **without a game dump**.

---

## Rule #1: Asset Policy & Legal Boundaries

Read [docs/asset-policy.md](docs/asset-policy.md) before committing anything.

- **Never commit game files or anything derived from them** (executables, assets, shaders, shader dumps, extracted tables, screenshots, saves, logs, or keys).
- **Never commit proprietary third-party binaries or headers** (Apple Metal Shader Converter `libmetalirconverter.dylib` / `libvictorymsc.dylib`, Apple GPTK / D3DMetal, Wine binaries, or console SDK headers).
- **Keep all runtime data outside the repository.** Every code path that writes derived data must guard its path with `victory_core::ensure_outside_repo`.
- **Tests that inspect real title files** must read their path from an environment variable, skip cleanly when unset, and assert on general properties rather than title snapshots.
- **Enforcement:** install the repository pre-commit hook immediately after cloning:
  ```bash
  cargo xtask install-hooks
  ```
  Both `.githooks/pre-commit` and CI run `cargo xtask policy` and the `ast-grep` static gate.

---

## Repository Map

Read [docs/architecture.md](docs/architecture.md) before modifying the GPU, Metal, shader, or unixlib layers.

| Path | Responsibility |
| --- | --- |
| `apps/victory/` | CLI front end (`victory.exe`: `run`, `warm`, `translate`, `inspect`, `census`, `config`) |
| `crates/victory-gpu/` | D3D12.X runtime, command lists, memory/heaps, native Metal renderer (`src/backend/metal*.rs`), MetalFX, native RT |
| `crates/victory-metal/` | Safe Rust bindings to `victorymetal`, MSC, binary PSO archives, residency sets, MetalFX |
| `crates/victory-shader/` | RDNA2 ISA → DXIL / Direct MSL recompiler, Wave64-on-Wave32 lowering, RT shader lifting |
| `crates/victory-loader/` | PE32+ loader, Rosetta masked-store rewriter, console CPU instruction patching |
| `crates/victory-hle/` | Console OS/kernel/xmem/DirectStorage/XAsync/GameInput/audio HLE |
| `crates/victory-formats/` | GFX10 texture layouts/detiling, XMA/Opus codecs, BCPack decoder |
| `crates/victory-flags/` | Central registry for `VICTORY_*` environment switches (`flag_var!`) |
| `native/victorymetal/` | Wine unixlib bridge (`victorymetal.dll` PE + `victorymetal.so` x86_64 Mach-O + `victorymetal-daemon` arm64 Mach-O; **LGPL-2.1-or-later**) |
| `launcher/macos/` | Native macOS GUI launcher (`MetalVI Launcher.app`) |
| `scripts/formal/` | Z3 shader-rewrite proofs and TLA+ concurrency models |
| `.ast-grep/` & `scripts/lint/` | Static `ast-grep` rules, baseline ratchet, and dead-flag checks |
| `xtask/` | Asset-policy validator and git hook installer |

---

## High-Impact Open Areas

Good areas to pick up right now:

1. **Standalone macOS Launcher (GitHub Release `.dmg`)** — Follow the complete implementation and release spec in [docs/standalone-macos-launcher.md](docs/standalone-macos-launcher.md) to remove the external `run-worker.sh` dependency from `Kind::Play`, bundle `victory.exe` + `victorymetal`, auto-materialize the user's Apple MSC into a writable app-support bridge directory, and ship a self-contained `.dmg`.
2. **Performance toward 30+ FPS (zero quality loss):**
   - **CPU submission & encoding** (`metal-submit`, descriptor refresh, command encoding overhead).
   - **GPU compute & shader lowering** (`victory-shader` Direct MSL / MSC optimizations, Apple9 register pressure, Wave64-on-Wave32 barrier diet).
   - **Native Metal Ray Tracing** (acceleration-structure build/refit throughput, ray-flag proofs, async compute/render overlap).
3. **Verification & Tooling:**
   - Z3 proofs for new shader IR rewrites and TLA+ models for lock/fence/lifetime state machines under `scripts/formal/`.
   - `loom` concurrency tests and `proptest` suites for barrier/slot/hazard invariants.
   - Native Metal probes for Apple Silicon GPU limits (M1–M5).
4. **Long-term:** Native ARM64 Wine + FEX groundwork to remove the Rosetta 2 dependency.

---

## Development Setup & Local Verification

### Toolchain
- Rust toolchain is pinned in `rust-toolchain.toml` (`1.100.1`, targets `x86_64-pc-windows-msvc` and `x86_64-pc-windows-gnullvm`).
- macOS cross-build tools:
  ```bash
  brew install zig llvm@22 lld@22
  rustup target add x86_64-pc-windows-gnullvm
  cargo install cargo-zigbuild
  ```
- Static lint tool (optional locally, enforced in CI):
  ```bash
  npm install --global @ast-grep/cli@0.51.3
  ```

### Required Checks Before Opening a PR

Run the checks matching your touched area (and everything CI runs in `.github/workflows/ci.yml`):

```bash
# 1. Asset policy & static lint gate (always required)
cargo xtask policy
ast-grep test
python3 -B scripts/lint/ast_grep_gate.py
python3 -B -m unittest discover -s scripts/lint

# 2. Formatting, Clippy, and workspace unit tests (mirrors CI)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
```

**On macOS** (when changing Rust, `native/victorymetal/`, or `launcher/macos/`):
```bash
# Unified macOS check (host tests + off-path rollback tests + loom + clippy + zigbuild)
scripts/macos/check.sh --fast

# Targeted Windows cross-compile
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
cargo zigbuild --release -p victory --target x86_64-pc-windows-gnullvm --locked

# Native Metal unixlib + its built-in C tests (encode_filter_test, as_async_test)
WINE_ROOT="/path/to/your/wine" native/victorymetal/build.sh

# macOS GUI launcher tests
cargo test --manifest-path launcher/macos/Cargo.toml --locked
```

---

## Engineering & Code Review Standards

Before submitting, review [CODING_STANDARDS.md](CODING_STANDARDS.md). Key invariants enforced during review:

- **Every `unsafe` block** across Wine/Metal FFI must carry a `// SAFETY:` comment explaining pointer validity, alignment, and lifetime/thread ownership.
- **No silent fallbacks or dropped GPU work:** never drop commands on lock contention, never hold submission/heap locks across PSO compilation or blocking waits, and keep all GPU waits bounded so shutdown cannot wedge Wine.
- **Register every new `VICTORY_*` switch in `victory-flags`** (`flag_var!`) — ad-hoc `std::env::var("VICTORY_...")` calls fail the `ast-grep` gate.
- **New performance levers start off by default** (`0`/`off`) with an explicit rollback path, until proven with clean paired measurements and zero visual regressions. Verify unit tests pass with both default-on and off-path rollback configurations.
- **Keep large modules maintainable:** do not grow files past the `xtask/src/policy.rs` 512 KiB file-size cap; split coherent logic into sibling modules.
- **Formal checks where appropriate:** non-trivial shader IR rewrites should include a Z3 equivalence script under `scripts/formal/`, and lock-free or cross-queue synchronization changes should include a `loom` test or TLA+ model.

---

## Performance Measurement Rules

Numbers without methodology will not be accepted as performance wins. When claiming a frame-time or FPS improvement:

1. **Paired comparison (A/B or ABBA)** on the same machine, same warm shader/PSO seed, and same cutscene/3D window.
2. **Quiet host & clean health:** report `0` GPU faults, `0` memory swapouts, `0` cold PSO hitches (`cold_pso_flag=0`), and host CPU/thermal state.
3. **Explicit Frame Generation setting:** set `VICTORY_METALFX_FG=0` for raw engine frame-time benchmarks (never compare FG-on against FG-off).
4. **Report spread and bottleneck:** include p50 and mean frame time (and FPS), GPU busy time, and whether the bottleneck was GPU compute/RT or CPU submission.
5. **Visual parity:** no quality downgrade, flickering, NaN flashes, or missing lighting/geometry.

---

## Pull Request Checklist & AI Agent Guidelines

1. **Keep PRs focused:** one logical change or lever per PR. Separate mechanical refactors from behavior changes.
2. **Show proof of verification:** include the exact commands you ran and their pass/fail summary in the PR description. Never claim tests ran if they were not executed.
3. **AI-assisted PRs are welcome** under the same engineering bar as human PRs:
   - Read `AGENTS.md`, `docs/architecture.md`, `docs/asset-policy.md`, and `CODING_STANDARDS.md` first.
   - Verify every change compiles and passes tests; remove dead code, speculative fallbacks, and unrelated edits.
   - State clearly what was verified locally vs. what still needs live Apple Silicon GPU testing.
4. **Licensing & attribution:**
   - Code in the main workspace is contributed under **GPL-3.0-or-later** ([LICENSE](LICENSE)).
   - Code in `native/victorymetal/` is contributed under **LGPL-2.1-or-later** (see `native/victorymetal/NOTICE.md`).
   - Credit upstream projects or papers when porting ideas or fixes, and ensure license compatibility.
