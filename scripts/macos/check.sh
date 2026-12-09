#!/usr/bin/env bash
# Unified deterministic macOS verification for MetalVI.
# Keeps Cargo artifacts per checkout and respects rust-toolchain.toml.
# An explicit CARGO_TARGET_DIR must be dedicated to this checkout.
#
# Usage:
#   scripts/macos/check.sh [--fast | --full | --build-only | --loom]
#     --fast and --full also run the loom models (--loom runs them alone).
#   scripts/macos/check.sh --msvc-check [cargo-check-args...]
#   scripts/macos/check.sh --msvc-test-build [cargo-args...]
#   scripts/macos/check.sh --msvc-release [--tag <name>]
#   scripts/macos/check.sh --msvc-candidate [--tag <name>]
#   scripts/macos/check.sh --clippy-diff <base_ref> [cargo-pkg-args...]
#   scripts/macos/check.sh --guard-shader-cache [--include-native] {<base_ref> [<head_ref>] | <base_ref>..<head_ref>}
#     Compare shader cache inputs at <base_ref> with HEAD, the index, and the working tree.
#     Pass <head_ref> or use <base_ref>..<head_ref> to compare commits only.
set -euo pipefail

MODE="${1:---full}"
if [[ $# -gt 0 ]]; then
    shift
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$REPO_ROOT"

case "$MODE" in
    --guard-shader-cache)
        include_native=0
        if [[ "${1:-}" == --include-native ]]; then
            include_native=1
            shift
        fi
        if [[ $# -lt 1 || $# -gt 2 || "${1:-}" == --* || "${2:-}" == --* ||
              "${1:-}" == *...* || "${2:-}" == *...* ]]; then
            echo "Usage: $0 --guard-shader-cache [--include-native] {<base_ref> [<head_ref>] | <base_ref>..<head_ref>}" >&2
            exit 2
        fi
        base_ref="$1"
        head_ref="${2:-}"
        committed_only=0
        if [[ $# -eq 2 ]]; then
            committed_only=1
        elif [[ "$base_ref" == *..* ]]; then
            committed_only=1
            head_ref="${base_ref#*..}"
            base_ref="${base_ref%%..*}"
        fi
        if ! base_commit="$(git rev-parse --verify --quiet --end-of-options "${base_ref}^{commit}")"; then
            printf '[check] Invalid base commit: %s\n' "$base_ref" >&2
            exit 2
        fi

        cache_paths=(
            crates/victory-shader
            crates/victory-gpu/src/shader_cache.rs
            crates/victory-metal/src/msc.rs
            native/victorymetal/src/unix/msc_unix.c
            native/victorymetal/src/msc.h
            native/victorymetal/src/msc_thunks.c
            Cargo.toml
        )
        if [[ "$include_native" -eq 1 ]]; then
            cache_paths+=(native/victorymetal ':(glob)crates/victory-metal/src/**/*.metal')
        fi
        if [[ "$committed_only" -eq 1 ]]; then
            if ! head_commit="$(git rev-parse --verify --quiet --end-of-options "${head_ref}^{commit}")"; then
                printf '[check] Invalid head commit: %s\n' "$head_ref" >&2
                exit 2
            fi
            changed_paths="$(git diff --name-only "$base_commit..$head_commit" -- "${cache_paths[@]}")"
            lock_refs=("$base_commit" "$head_commit")
            comparison="in $base_ref..$head_ref"
        else
            changed_paths="$(
                git diff --name-only "$base_commit..HEAD" -- "${cache_paths[@]}" &&
                git diff --cached --name-only "$base_commit" -- "${cache_paths[@]}" &&
                git diff --name-only "$base_commit" -- "${cache_paths[@]}"
            )"
            lock_refs=("$base_commit")
            comparison="since $base_ref"
        fi
        if ! python3 scripts/macos/shader_cache_lock_diff.py "${lock_refs[@]}"; then
            changed_paths+="${changed_paths:+$'\n'}Cargo.lock"
        fi
        if [[ -n "$changed_paths" ]]; then
            echo "[check] Shader cache inputs changed $comparison:" >&2
            printf '%s\n' "$changed_paths" | LC_ALL=C sort -u >&2
            exit 1
        fi

        echo "[check] OK ($MODE)"
        exit 0
        ;;
esac

RUNTIME_ROOT="${METALVI_RUNTIME_DIR:-$HOME/metalvi-runtime}"
MSVC_TARGET=x86_64-pc-windows-msvc
MSVC_TARGET_ROOT="${VICTORY_MSVC_TARGET_ROOT:-$RUNTIME_ROOT/cargo-target-msvc}"
# Cargo's workspace-relative fingerprints can reuse newer artifacts from
# another worktree even when that worktree has different source files.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
if [[ ${CARGO_BUILD_JOBS+x} ]]; then
    JOBS="$CARGO_BUILD_JOBS"
elif [[ -e "$RUNTIME_ROOT/.gpu-worker.lock" ]]; then
    JOBS=3
else
    JOBS="$(sysctl -n hw.ncpu)"
    if (( JOBS > 8 )); then
        JOBS=8
    fi
fi

configure_sccache() {
    if [[ "${VICTORY_SCCACHE:-1}" != 0 && -z "${RUSTC_WRAPPER+x}" ]]; then
        if command -v sccache >/dev/null; then
            export RUSTC_WRAPPER="$(command -v sccache)"
        elif [[ -x /opt/homebrew/bin/sccache ]]; then
            export RUSTC_WRAPPER=/opt/homebrew/bin/sccache
        fi
    fi
    case "$MODE" in
        --fast|--full|--build-only|--loom|--msvc-check|--msvc-test-build|--msvc-release)
            local wrapper="${RUSTC_WRAPPER:-}"
            if [[ "${wrapper##*/}" == sccache ]]; then
                # sccache cannot cache incremental Rust compilations.
                export CARGO_INCREMENTAL=0
            fi
            ;;
    esac
}

case "$MODE" in
    --fast|--full|--build-only|--loom|--msvc-check|--msvc-test-build|--msvc-release|--msvc-candidate)
        configure_sccache
        ;;
esac

# Ensure pre-commit asset-policy hook is wired in this git repo.
HOOKS_PATH="$(git config --get core.hooksPath || true)"
if [[ "$HOOKS_PATH" != ".githooks" ]]; then
    echo "[check] wiring core.hooksPath=.githooks"
    git config core.hooksPath .githooks
fi

run_policy() {
    echo "[check] cargo xtask policy"
    cargo xtask policy
    run_lint
}

# The ast-grep rules over the whole working tree (the hook sees only what is
# staged) and the gate's own tests. Without ast-grep the gate says so and passes.
run_lint() {
    echo "[check] ast-grep gate"
    python3 -B scripts/lint/ast_grep_gate.py
    echo "[check] scripts/lint tests"
    python3 -B -m unittest discover -s scripts/lint
}

run_host_tests() {
    echo "[check] host unit tests (-j $JOBS)"
    cargo test -j "$JOBS" --locked \
        -p victory-shader -p victory-formats -p victory-loader -p victory-gpu -p victory-metal -p victory-hle -p victory-pe --lib
    # The levers on by default: their off path (the rollback) runs too.
    echo "[check] victory-gpu unit tests with the default-on levers off (-j $JOBS)"
    env $DEFAULT_ON_LEVERS_OFF cargo test -j "$JOBS" --locked -p victory-gpu --lib
}

# `KEY=0` for each lever that is on by default; off is its rollback.
DEFAULT_ON_LEVERS_OFF="VICTORY_METAL_HAZARD_WAVE_FAST=0 VICTORY_METAL_SLOTRANGES_RESOLVE_FAST=0 \
VICTORY_METAL_RT_SUBMIT_FAST=0 VICTORY_METAL_REFRESH_FAST=0 VICTORY_METAL_HS_PENDING_V2=0 \
VICTORY_METAL_PENDING_OFFLOCK_V2=0 VICTORY_METAL_DIRTY_HEAP_BOUNDARY=0 VICTORY_METAL_CB_BUBBLE_CUT=0 \
VICTORY_METAL_CCS_SLOT_ACCESS_FAST=0 VICTORY_METAL_PART_CACHE_DELTA=0 VICTORY_METAL_COMPUTE_WRITE_FOLD=0 \
VICTORY_METAL_TBDR_HOIST_OTHER=0 VICTORY_METAL_TEX_SHAPE_REUSE=0 VICTORY_METAL_COPY_BUFFER_IN_CS=0 \
VICTORY_METAL_THREAD_QOS=0 VICTORY_TITLE_THREAD_QOS=0 VICTORY_METAL_THREAD_QOS_FALLBACK=0"


# victory-gpu's loom models (`metal_pending_offlock_v2_loom.rs`). Only
# `loom_tests` are valid in a `--cfg loom` build; its own target dir keeps the
# loom flags from rebuilding the host artifacts.
run_loom_models() {
    echo "[check] loom models (-j $JOBS)"
    CARGO_TARGET_DIR="$CARGO_TARGET_DIR/loom" RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--cfg loom" \
        cargo test -j "$JOBS" --locked -p victory-gpu --lib loom_tests
}

run_clippy() {
    echo "[check] host clippy (-j $JOBS)"
    cargo clippy -j "$JOBS" --locked \
        -p victory-shader -p victory-formats -p victory-loader -p victory-gpu -p victory-metal --lib \
        -- -D warnings
}

export_msvc_tools() {
    local llvm=/opt/homebrew/opt/llvm@22/bin
    export CC_MASM_ASM_x86_64_pc_windows_msvc="$llvm/llvm-ml"
    export AR_x86_64_pc_windows_msvc="$llvm/llvm-lib"
    export CC_x86_64_pc_windows_msvc="$llvm/clang-cl --target=$MSVC_TARGET"
}

export_xwin_env() {
    if [[ ! -x "$RUNTIME_ROOT/bin/cargo-xwin" ]]; then
        echo "[check] Missing executable $RUNTIME_ROOT/bin/cargo-xwin. Install the local cargo-xwin binary first." >&2
        return 1
    fi
    export_msvc_tools
    export XWIN_CACHE_DIR="${XWIN_CACHE_DIR:-$RUNTIME_ROOT/xwin-cache}"
    # Keep LLVM 22 first when cargo-xwin looks up clang-cl.
    export PATH="$RUNTIME_ROOT/bin:$PATH:/opt/homebrew/opt/llvm/bin"
}

run_msvc_release() {
    local tag
    if [[ $# -ne 0 ]]; then
        if [[ $# -ne 2 || "$1" != "--tag" ]]; then
            echo "Usage: $0 --msvc-release [--tag <name>]" >&2
            return 2
        fi
        tag="$2"
        if [[ ! "$tag" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] ||
            [[ "$(printf '%s' "$tag" | tr '[:upper:]' '[:lower:]')" =~ ^(debug|release|x86_64-pc-windows-msvc)$ ]]; then
            printf '[check] Invalid MSVC release tag: %s\n' "$tag" >&2
            return 2
        fi
    fi

    export_xwin_env
    python3 scripts/macos/msvc_candidate.py --release-root "$MSVC_TARGET_ROOT" --jobs="$JOBS" "$@"
}

run_windows_build() {
    echo "[check] Windows release zigbuild (-j $JOBS, CARGO_TARGET_DIR=$CARGO_TARGET_DIR)"
    cargo zigbuild -j "$JOBS" --release -p victory --target x86_64-pc-windows-gnullvm --locked
    stage_windows_build
}

stage_windows_build() (
    local stage="$REPO_ROOT/native/victorymetal/build/wine-stage"
    local source="$CARGO_TARGET_DIR/x86_64-pc-windows-gnullvm/release/victory.exe"
    local revision status temp_dir digest
    revision="$(git rev-parse HEAD)"
    status="$(git status --porcelain)"
    if [[ -n "$status" ]]; then
        revision="$revision-dirty"
    fi

    mkdir -p "$stage"
    temp_dir="$(mktemp -d "$stage/.victory.XXXXXX")"
    trap 'rm -rf "$temp_dir"' EXIT
    cp -c "$source" "$temp_dir/victory.exe" 2>/dev/null || cp "$source" "$temp_dir/victory.exe"
    digest="$(shasum -a 256 "$temp_dir/victory.exe")"
    printf '%s\n%s\n' "$revision" "${digest%% *}" > "$temp_dir/victory.build-rev"
    mv -f "$temp_dir/victory.exe" "$stage/victory.exe"
    mv -f "$temp_dir/victory.build-rev" "$stage/victory.build-rev"
)

run_windows_test_check() {
    echo "[check] Windows --tests compile check (-j $JOBS)"
    cargo zigbuild -j "$JOBS" --tests \
        -p victory-gpu -p victory-hle -p victory-metal -p victory-shader -p victory \
        --target x86_64-pc-windows-gnullvm --locked
}

run_gpu_clock_selftest() (
    local scratch
    scratch="$(mktemp -d)"
    trap 'rm -rf "$scratch"' EXIT
    clang -fblocks -framework Foundation -framework QuartzCore \
        native/victorymetal/test/gpu_clock.m -o "$scratch/test"
    env -u VICTORY_GPU_CLOCK_FILE "$scratch/test" disabled "$scratch/disabled.bin"
    VICTORY_GPU_CLOCK_FILE= "$scratch/test" disabled "$scratch/empty.bin"
    VICTORY_GPU_CLOCK_FILE="$scratch/clock.bin" "$scratch/test" enabled "$scratch/clock.bin"
)

run_script_selftests() {
    echo "[check] analyze_frame_profile.py --selftest"
    python3 scripts/macos/analyze_frame_profile.py --selftest
    echo "[check] eviction-oracle.py --selftest"
    python3 scripts/macos/eviction-oracle.py --selftest
    echo "[check] clippy_diff.py --selftest"
    python3 scripts/macos/clippy_diff.py --selftest
    echo "[check] shader_cache_lock_diff.py --selftest"
    python3 scripts/macos/shader_cache_lock_diff.py --selftest
    echo "[check] GPU clock CPU-only selftest"
    run_gpu_clock_selftest
    echo "[check] wave-preflight.py --selftest"
    python3 scripts/macos/wave-preflight.py --selftest
}

native_bridge_stage_is_fresh() {
    python3 - "$1" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

bridge = Path(sys.argv[1])
committed_at = subprocess.check_output(["git", "log", "-1", "--format=%ct", "HEAD", "--", f"{bridge}/"]).strip()
if not committed_at:
    sys.exit(1)
inputs = subprocess.check_output([
    "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
    "--", f"{bridge}/", f":(exclude){bridge}/build/",
]).split(b"\0")
converter = Path("/usr/local/lib/libmetalirconverter.dylib")
stage = bridge / "build/wine-stage"
binaries = ("x86_64-unix/victorymetal.so", "x86_64-unix/libvictorymsc.dylib", "x86_64-windows/victorymetal.dll")
try:
    newest_input = max((Path(os.fsdecode(name)).stat().st_mtime_ns for name in inputs if name), default=0)
    converter_mtime = converter.stat().st_mtime_ns if converter.is_file() else 0
    newest = max(int(committed_at) * 1_000_000_000, newest_input, converter_mtime)
    fresh = all((stage / name).is_file() and (stage / name).stat().st_mtime_ns >= newest for name in binaries)
except FileNotFoundError:
    fresh = False
sys.exit(0 if fresh else 1)
PY
}

run_native_bridge_if_needed() {
    local bridge=native/victorymetal changes
    [[ -x "$REPO_ROOT/$bridge/build.sh" ]] || return 0
    if [[ "${VICTORY_REBUILD_BRIDGE:-0}" != 1 ]]; then
        if [[ "$MODE" == "--full" ]]; then
            changes="$(git status --porcelain --untracked-files=all -- "$bridge/" ":(exclude)$bridge/build/")"
            if [[ -z "$changes" ]] && native_bridge_stage_is_fresh "$bridge"; then
                echo "[check] native/victorymetal wine-stage up to date (skipping rebuild)"
                return 0
            fi
        elif git diff --quiet HEAD -- "$bridge/" ":(exclude)$bridge/build/"; then
            return 0
        fi
    fi
    echo "[check] native/victorymetal/build.sh"
    "$REPO_ROOT/$bridge/build.sh"
}

case "$MODE" in
    --fast)
        run_policy
        run_host_tests
        run_loom_models
        run_windows_build
        ;;
    --build-only)
        run_windows_build
        run_native_bridge_if_needed
        ;;
    --loom)
        run_loom_models
        echo "[check] OK ($MODE)"
        exit 0
        ;;
    --full)
        run_policy
        run_script_selftests
        run_host_tests
        run_loom_models
        run_clippy
        run_windows_build
        run_windows_test_check
        run_native_bridge_if_needed
        ;;
    --msvc-check)
        export_msvc_tools
        if [[ $# -eq 0 ]]; then
            set -- -p victory-shader -p victory-metal -p victory-gpu -p victory-hle -p victory
        fi
        run_policy
        cargo check -j "$JOBS" --locked --target x86_64-pc-windows-msvc --tests "$@"
        echo "[check] OK ($MODE)"
        exit 0
        ;;
    --msvc-test-build)
        export_xwin_env
        if [[ $# -eq 0 ]]; then
            set -- -p victory-metal -p victory-gpu -p victory
        fi
        cargo xwin test -j "$JOBS" --locked --target "$MSVC_TARGET" --no-run "$@"
        echo "[check] OK ($MODE)"
        exit 0
        ;;
    --msvc-candidate)
        export_xwin_env
        python3 scripts/macos/msvc_candidate.py --cache-root "$RUNTIME_ROOT/cargo-candidates" --jobs "$JOBS" "$@"
        exit 0
        ;;
    --msvc-release)
        run_msvc_release "$@"
        echo "[check] OK ($MODE)"
        exit 0
        ;;
    --clippy-diff)
        if [[ $# -lt 1 ]]; then
            echo "Usage: $0 --clippy-diff <base_ref> [cargo-pkg-args...]" >&2
            exit 2
        fi
        python3 scripts/macos/clippy_diff.py "$REPO_ROOT" "$JOBS" "$@"
        echo "[check] OK ($MODE)"
        exit 0
        ;;
    *)
        echo "Usage: $0 [--fast | --full | --build-only | --loom | --msvc-check [cargo-check-args...] | --msvc-test-build [cargo-args...] | --msvc-release [--tag <name>] | --msvc-candidate [--tag <name>] | --clippy-diff <base_ref> [cargo-pkg-args...] | --guard-shader-cache [--include-native] {<base_ref> [<head_ref>] | <base_ref>..<head_ref>}]" >&2
        exit 2
        ;;
esac

echo "[check] OK ($MODE) binary=$REPO_ROOT/native/victorymetal/build/wine-stage/victory.exe"
