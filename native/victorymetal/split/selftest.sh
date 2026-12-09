#!/bin/zsh
# Split bridge host self-test: no GPU, no daemon, no cargo. ~3 s of clang.
#  (a) every PE export a production caller reaches maps to an implemented
#      split_classes.h row (split_inventory.py --check, r-opus P1-1), and
#      ownership is declared wherever the unix side returns an object (P1-4);
#  (b) chain tables are current and every handle field rejects bit 63 (P1-2);
#  (c) table rows, relocation and copy-back (split_selftest.c), x86_64 + arm64.
set -euo pipefail
HERE=${0:A:h}
cd "$HERE"
OUT=${OUT:-$HERE/../build/split-selftest}
mkdir -p "$OUT"
python3 -I split_inventory.py --check --tsv "$OUT/inventory.tsv"
python3 -I gen_split_chain.py --check
for arch in x86_64 arm64; do
  clang -arch $arch -O1 -Wall -Werror -I../src -I. -o "$OUT/split_selftest_$arch" split_selftest.c split_marshal.c
done
arch -x86_64 "$OUT/split_selftest_x86_64"
"$OUT/split_selftest_arm64"
echo "split selftest (tables, chains, roundtrip): PASS"

# --ipc: also drive the real arm64 daemon over the real transport with nil
# Metal receivers (no MTLDevice is made): spawn, slots, fenced sync, ring wrap,
# 24 threads, kill -9 (needs build/victorymetal-daemon from build.sh).
if [[ "${1:-}" == --ipc ]]; then
  clang -arch x86_64 -fblocks -ObjC -O2 -DSB_IPC_TEST -Wall -Werror -Wno-unused-function -I../src -I../src/airconv -I. \
    -o "$OUT/split_ipc_test" split_ipc_test.c split_proxy.m split_marshal.c -framework Foundation -framework QuartzCore -framework IOSurface
  # #5981 VICTORY_METAL_ASYNC_AS_ENCODE: unset (the base), then ring and shadow tickets
  for as_mode in "" 1 shadow; do
    VICTORY_METAL_ASYNC_AS_ENCODE="$as_mode" VICTORY_METAL_SPLIT_BRIDGE=1 VICTORY_METAL_SPLIT_SELFTEST=1 \
      VICTORY_METAL_SPLIT_DAEMON="$HERE/../build/victorymetal-daemon" arch -x86_64 "$OUT/split_ipc_test"
  done
fi
