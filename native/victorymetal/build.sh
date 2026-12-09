#!/bin/bash
# victorymetal: MetalVI's Wine unixlib for Metal (PE victorymetal.dll + x86_64
# Mach-O victorymetal.so). The Metal object layer is dxmt's winemetal
# (LGPL-2.1-or-later, see LICENSE.dxmt and NOTICE.md); airconv is stubbed out
# (shaders go through Metal Shader Converter instead).
#
# usage: build.sh [--install]      WINE_ROOT=<wine install>
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PROJECT=$(cd "$HERE/../../.." && pwd)
OUT="${OUT:-$HERE/build}"
SRC="$HERE/src"
mkdir -p "$OUT"

if [ -z "${WINE_ROOT:-}" ]; then
  for cand in \
    "$PROJECT/runtime-env/wine-gamesir" \
    "$HOME/Library/Application Support/com.gamemac.www/wine-engine/containers/wine_installations/"* \
    "/Applications/CrossOver Preview.app/Contents/SharedSupport/CrossOver" \
    "/Applications/CrossOver.app/Contents/SharedSupport/CrossOver"; do
    if [ -f "$cand/lib/wine/x86_64-unix/winemac.so" ] && [ -f "$cand/lib/wine/x86_64-unix/ntdll.so" ]; then
      WINE_ROOT="$cand"
      break
    fi
  done
fi
WINE="${WINE_ROOT:-}"
if [ -z "$WINE" ] || [ ! -f "$WINE/lib/wine/x86_64-unix/winemac.so" ]; then
  echo "no Wine with x86_64-unix/winemac.so found (set WINE_ROOT)" >&2
  exit 1
fi

# Headers: use external Wine headers if present, otherwise generate a minimal
# wine/unixlib.h shim around our bundled src/wineunixlib.h.
HDR="${WINE_HEADERS:-$WINE}"
INC=("-I$SRC" "-I$SRC/airconv")
if [ -f "$HDR/include/wine/unixlib.h" ]; then
  INC+=("-I$HDR/include" "-I$HDR/include/wine" "-I$HDR/include/wine/windows")
else
  mkdir -p "$OUT/inc/wine"
  cat > "$OUT/inc/wine/unixlib.h" << 'EOF'
#include "wineunixlib.h"
#ifndef MemoryWineUnixFuncs
#define MemoryWineUnixFuncs 1000
#endif
#ifndef RTL_CONSTANT_STRING
#define RTL_CONSTANT_STRING(s) { sizeof(s) - sizeof((s)[0]), sizeof(s), (WCHAR *)(s) }
#endif
extern NTSTATUS WINAPI LdrGetDllHandle(LPCWSTR load_path, ULONG flags, const UNICODE_STRING *name, HMODULE *base);
extern void *WINAPI RtlFindExportedRoutineByName(HMODULE module, const char *name);
extern NTSTATUS WINAPI NtQueryVirtualMemory(HANDLE process, LPCVOID addr, int info_class, PVOID buffer, SIZE_T len, SIZE_T *res_len);
EOF
  INC+=("-I$OUT/inc")
fi

DEFS=(-D__WINE_PE_BUILD -D__WINESRC__ -DNOMINMAX -DNDEBUG -D_WIN32_WINNT=0x0a00)

# PE side. mingw's intrin.h emits a global __fastfail in every TU: give each its own name.
i=0; OBJS=()
for f in "$SRC/main.c" "$SRC/winemetal_thunks.c" "$SRC/airconv_thunks.c" "$SRC/msc_thunks.c" "$SRC/metalfx_thunks.c" "$SRC/frame_profile_thunks.c" "$SRC/pass_thunks.c" "$SRC/rt_thunks.c" "$HERE/third_party/wine_unix_lib.c"; do
  i=$((i+1)); o="$OUT/pe_$(basename "$f" .c).o"
  zig cc -target x86_64-windows-gnu -c -O2 "${DEFS[@]}" -D"__fastfail=__vm_fastfail_$i" "${INC[@]}" -o "$o" "$f"
  OBJS+=("$o")
done
zig cc -target x86_64-windows-gnu -shared -O2 -o "$OUT/victorymetal.dll" "${OBJS[@]}" -lntdll

if [ -x "$WINE/bin/winebuild" ]; then
  "$WINE/bin/winebuild" --builtin "$OUT/victorymetal.dll"
else
  python3 - "$OUT/victorymetal.dll" << 'PY'
import struct, sys
p = sys.argv[1]
data = bytearray(open(p, "rb").read())
e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
assert e_lfanew >= 0x60, f"e_lfanew too small: {hex(e_lfanew)}"
data[0x40:0x60] = b"Wine builtin DLL" + b"\x00" * 16
open(p, "wb").write(data)
PY
fi

# Metal Shader Converter under a name of its own: D3DMetal ships an older
# libmetalirconverter with the same install name, and dyld would hand one
# process one of the two for both (D3DMetal then fails to load, or we get
# the old API). Ad-hoc signed after the rename.
MSC_LIB="$OUT/libvictorymsc.dylib"
if [ ! -f "$MSC_LIB" ] || [ /usr/local/lib/libmetalirconverter.dylib -nt "$MSC_LIB" ]; then
  cp /usr/local/lib/libmetalirconverter.dylib "$MSC_LIB"
  chmod u+w "$MSC_LIB"
  install_name_tool -id @rpath/libvictorymsc.dylib "$MSC_LIB"
  codesign -f -s - "$MSC_LIB"
fi

# Unix side: x86_64 (the whole wine runs under Rosetta); finds winemac.so/ntdll.so next to it.
# split/split_proxy.m is the x86_64 half of the split bridge: its constructor
# routes the unix calls to the daemon unless VICTORY_METAL_SPLIT_BRIDGE=0 (SPEC d-split-bridge).
UNIX_SRCS=("$SRC/unix/winemetal_unix.c" "$SRC/unix/cache.c" "$SRC/unix/airconv_stubs.c" "$SRC/unix/msc_unix.c" "$SRC/unix/vm_unix.m" "$SRC/unix/metalfx_unix.m" "$SRC/unix/frame_profile_unix.m" "$SRC/unix/rt_unix.m")
SPLIT="$HERE/split"
clang -arch x86_64 -dynamiclib -fblocks -ObjC -O2 -DNDEBUG -I"$SRC" -I"$SRC/airconv" -I"$SPLIT" \
  -o "$OUT/victorymetal.so" "${UNIX_SRCS[@]}" "$SPLIT/split_proxy.m" "$SPLIT/split_marshal.c" \
  -I/usr/local/include "$MSC_LIB" \
  -Wl,-install_name,@rpath/victorymetal.so -Wl,-rpath,@loader_path \
  "$WINE/lib/wine/x86_64-unix/winemac.so" "$WINE/lib/wine/x86_64-unix/ntdll.so" \
  -weak_framework CoreFoundation -weak_framework Metal -framework MetalFX -weak_framework Foundation \
  -weak_framework CoreGraphics -weak_framework QuartzCore -weak_framework ColorSync -weak_framework Cocoa \
  -weak_framework IOSurface -lsqlite3

# Split bridge daemon: the same unix sources, native arm64, no Wine. Spawned by
# victorymetal.so from its own directory (on by default; VICTORY_METAL_SPLIT_BRIDGE=0 turns it off).
clang -arch arm64 -fblocks -ObjC -O2 -DNDEBUG -DVM_SPLIT_DAEMON -I"$SRC" -I"$SRC/airconv" -I"$SPLIT" \
  -o "$OUT/victorymetal-daemon" "${UNIX_SRCS[@]}" "$SPLIT/split_daemon.m" "$SPLIT/split_marshal.c" \
  -I/usr/local/include "$MSC_LIB" -Wl,-rpath,@loader_path \
  -framework CoreFoundation -framework Metal -framework MetalFX -framework Foundation -framework CoreGraphics \
  -framework QuartzCore -framework ColorSync -framework Cocoa -framework IOSurface -lsqlite3
codesign -f -s - "$OUT/victorymetal-daemon"

# C smoke test (zero-copy compute through the unixlib)
zig cc -target x86_64-windows-gnu -O1 -I"$SRC" -I"$SRC/airconv" -o "$OUT/victorymetal_smoke.exe" "$HERE/test/smoke.c" "$OUT/victorymetal.dll"

# Redundant-send filter of VICTORY_METAL_BRIDGE_ENCODE_FAST (pure C, host run).
clang -std=gnu2x -O1 -Wall -Wextra -Werror -I"$SRC" -I"$SRC/airconv" -o "$OUT/encode_filter_test" \
  "$HERE/tests/encode_filter.c"
"$OUT/encode_filter_test" 2000

# VICTORY_METAL_ASYNC_AS_ENCODE status words and pass loop (as_async.h, pure C, host run).
clang -std=gnu2x -O1 -Wall -Wextra -Werror -pthread -I"$SRC" -o "$OUT/as_async_test" "$HERE/tests/as_async.c"
"$OUT/as_async_test" 20000

# Acceleration structure smoke test: built here, run by hand on a GPU worker
# only (it calls rt_unix.m directly, without Wine).
clang -arch x86_64 -fblocks -ObjC -O1 -I"$SRC" -o "$OUT/rt_smoke" "$HERE/tests/rt_smoke.m" \
  "$SRC/unix/rt_unix.m" "$SRC/unix/frame_profile_unix.m" -framework Metal -framework Foundation

# Always stage in a standalone WINEDLLPATH tree so any Wine can load it without mutating Wine's install dir.
STAGE="$OUT/wine-stage"
mkdir -p "$STAGE/x86_64-windows" "$STAGE/x86_64-unix"
cp -f "$OUT/victorymetal.dll" "$STAGE/x86_64-windows/"
cp -f "$OUT/victorymetal.so" "$OUT/victorymetal-daemon" "$OUT/libvictorymsc.dylib" "$STAGE/x86_64-unix/"

if [ "${1:-}" = "--install" ]; then
  cp "$OUT/victorymetal.dll" "$WINE/lib/wine/x86_64-windows/"
  cp "$OUT/victorymetal.so" "$OUT/victorymetal-daemon" "$OUT/libvictorymsc.dylib" "$WINE/lib/wine/x86_64-unix/"
  echo "installed into $WINE"
fi
ls -lh "$OUT/victorymetal.dll" "$OUT/victorymetal.so" "$OUT/victorymetal-daemon" "$OUT/victorymetal_smoke.exe"
