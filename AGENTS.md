# MetalVI Contributor & Agent Guide

## Navigation

- **Architecture and crate map.** Read `docs/architecture.md` before changing `victory-gpu`, `victory-metal`, `victory-shader`, or `native/victorymetal/`. The CLI lives in `apps/victory/`, and the macOS GUI launcher lives in `launcher/macos/`.
- **Asset policy.** Read `docs/asset-policy.md` before adding any non-code file or large constant table. Every commit must pass `.githooks/pre-commit` (`cargo xtask install-hooks`).
- **macOS build and checks.** Run `scripts/macos/check.sh` before committing Rust or `native/victorymetal/` edits. Each checkout uses its own `target/` by default. The script uses `rust-toolchain.toml`, `llvm@22`, `lld@22`, host tests, `clippy`, `ast-grep`, and `cargo zigbuild --locked`.
  - `scripts/macos/check.sh --msvc-check [-p <crate>...]` for a targeted MSVC compile check.
  - `scripts/macos/check.sh --msvc-test-build` to link Windows tests.
  - `scripts/macos/check.sh --clippy-diff <base_ref> [-p <crate>...]` to check Clippy warnings on touched Rust files.
- **Static & formal verification.** Run `python3 -B scripts/lint/ast_grep_gate.py` for static rules (`.ast-grep/rules/`) and see `scripts/formal/` for Z3 / TLA+ model checks.
- **Code review.** See `CODING_STANDARDS.md` for style and review standards.
