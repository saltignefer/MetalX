#!/usr/bin/env bash
set -euo pipefail

# Build standalone native macOS M3 Max shader replay & bit-verify CLI (< 1s, zero Wine).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/shader_replay.mm"
OUT="${1:-${SCRIPT_DIR}/shader_replay}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: shader_replay requires macOS with Metal.framework (current host: $(uname -s))" >&2
  exit 1
fi

clang++ -std=c++17 -O2 -Wall -Wextra -fobjc-arc \
  -framework Metal -framework Foundation \
  "${SRC}" -o "${OUT}"

echo "built ${OUT}"
