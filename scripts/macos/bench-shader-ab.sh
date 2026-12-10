#!/usr/bin/env bash
# Build (cached) and run the compute shader A/B verifier and microbenchmark
# scripts/macos/benchmarks/shader_ab_bench.m. Arguments go to the binary as is;
# see scripts/macos/benchmarks/README.md or `bench-shader-ab.sh --help`.
#
#   scripts/macos/bench-shader-ab.sh --self-test
#   scripts/macos/bench-shader-ab.sh --base-dxil base.dxil --new-dxil new.dxil --grid 120,68,1
#
# SHADER_AB_BIN (default /tmp/shader_ab_bench) is the cached binary; it is
# rebuilt when the source or the converter header is newer or the flags
# change. METAL_IRCONVERTER_INCLUDE (default /usr/local/include) holds
# metal_irconverter/metal_irconverter.h; without it only MSL inputs work.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="$ROOT/scripts/macos/benchmarks/shader_ab_bench.m"
BIN=${SHADER_AB_BIN:-/tmp/shader_ab_bench}
CC=${CC:-clang}
INC=${METAL_IRCONVERTER_INCLUDE:-/usr/local/include}
HDR="$INC/metal_irconverter/metal_irconverter.h"

FLAGS=(-fobjc-arc -O2 -Wall -Wextra -framework Metal -framework Foundation)
[ -f "$HDR" ] && FLAGS+=("-I$INC")

build() {
  local want="$CC ${FLAGS[*]}"
  if [ -x "$BIN" ] && [ ! "$SRC" -nt "$BIN" ] && { [ ! -f "$HDR" ] || [ ! "$HDR" -nt "$BIN" ]; } &&
     [ "$(cat "$BIN.flags" 2>/dev/null)" = "$want" ]; then
    return
  fi
  [ -f "$HDR" ] || echo "bench-shader-ab: $HDR not found; building for MSL inputs only" >&2
  local tmp="$BIN.tmp.$$"
  "$CC" "${FLAGS[@]}" "$SRC" -o "$tmp"
  mv "$tmp" "$BIN"
  printf '%s\n' "$want" > "$BIN.flags"
}

# Two tiny kernels in the packed MSL layout of --root const:4,uav:0,srv:1:
# 16 bytes of constants, then the u0 and t1 addresses. The second flips bit 0
# of output dword 777, which the verifier must report.
selftest_kernel() {
  cat <<EOF
#include <metal_stdlib>
using namespace metal;

struct Entry { device uint *va; ulong texture_view; ulong metadata; };
struct TopLevel { uint c[4]; device uint *out; device const uint *in; };

kernel void ab_selftest(constant TopLevel &tl [[buffer(2)]],
                        device const Entry *heap [[buffer(0)]],
                        uint3 tid [[thread_position_in_grid]],
                        uint3 grid [[threads_per_grid]]) {
    uint i = tid.x + grid.x * (tid.y + grid.y * tid.z);
    if (i >= tl.c[0]) return;
    device const uint *h = heap[tl.c[2] & 15u].va;
    uint v = tl.in[i & 1023u] ^ h[i & 255u] ^ tl.c[1];
    for (uint k = 0; k < 64u; ++k) v = (v ^ (v >> 13)) * 1664525u + 1013904223u + k;
    tl.out[i] = v ^ ($1);
}
EOF
}

self_test() {
  local dir
  dir=$(mktemp -d "${TMPDIR:-/tmp}/shader-ab-selftest.XXXXXX")
  # Expanded now: under `set -u` the EXIT trap runs after `dir` is out of scope.
  trap "rm -rf '$dir'" EXIT
  selftest_kernel "0u" > "$dir/base.metal"
  selftest_kernel "0u" > "$dir/same.metal"
  selftest_kernel "(i == 777u ? 1u : 0u)" > "$dir/flip.metal"
  local common=(--base-msl "$dir/base.metal" --root const:4,uav:0,srv:1 --user-data 1024,0x1234,3,0
                --grid 16,1,1 --threads 64,1,1 --buf-kb 64 --out-bufs 4 --heap-slots 64 --sampler-slots 4)
  local out rc ok=1

  set +e
  out=$("$BIN" "${common[@]}" --new-msl "$dir/same.metal" --iters 50 --warmup 5 2>&1)
  rc=$?
  set -e
  printf '%s\n' "$out"
  if [ $rc -ne 0 ] || ! grep -q '^VERIFY: PASS' <<<"$out" || ! grep -q '^TIMING: ' <<<"$out" ||
     grep -q 'base changed 0 dwords' <<<"$out"; then
    echo "SELF-TEST: identical kernels did not pass (exit $rc)" >&2
    ok=0
  fi

  set +e
  out=$("$BIN" "${common[@]}" --new-msl "$dir/flip.metal" --verify-only 2>&1)
  rc=$?
  set -e
  printf '%s\n' "$out"
  if [ $rc -ne 1 ] || ! grep -q '^VERIFY: FAIL' <<<"$out" ||
     ! grep -q 'first_diff_buffer="uav u0 space1" first_diff_byte=3108 first_diff_dword=777' <<<"$out"; then
    echo "SELF-TEST: the one-bit difference was not caught at u0 dword 777 (exit $rc)" >&2
    ok=0
  fi

  if [ $ok -eq 1 ]; then
    echo "SELF-TEST: PASS"
  else
    echo "SELF-TEST: FAIL"
    exit 1
  fi
}

build
if [ "${1:-}" = "--self-test" ]; then
  self_test
else
  exec "$BIN" "$@"
fi
