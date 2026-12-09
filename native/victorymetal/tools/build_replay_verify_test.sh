#!/usr/bin/env bash
set -euo pipefail

# Build and run the host tests of `replay_verify.h`, the portable half of shader_replay
# (comparison, decoders, tolerances, verdicts, manifest pair). Plain C++17: runs on Linux
# and macOS, no Metal. `replay_verify_test.mm` holds no Objective-C; it is compiled as C++.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-${TMPDIR:-/tmp}/replay_verify_test}"
CXX="${CXX:-clang++}"

"${CXX}" -std=c++17 -O1 -g -Wall -Wextra -Werror -x c++ \
  "${SCRIPT_DIR}/replay_verify_test.mm" -o "${OUT}"
"${OUT}"
