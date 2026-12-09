#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 <Wine root> <patched winecoreaudio.so> <new Wine root>" >&2
    exit 2
fi

base=$(cd "$1" && pwd -P)
driver=$2
stage_parent=$(cd "$(dirname "$3")" && pwd -P)
stage="$stage_parent/$(basename "$3")"
unix_dir=lib/wine/x86_64-unix

if [[ ! -x "$base/$unix_dir/wine" || ! -f "$base/$unix_dir/ntdll.so" ||
      ! -f "$base/$unix_dir/winecoreaudio.so" || ! -x "$base/bin/wineserver" ||
      ! -f "$driver" ]]; then
    echo "Provide a Wine installation with an x86_64 Unix loader and its rebuilt CoreAudio driver." >&2
    exit 1
fi
if ! lipo -verify_arch x86_64 "$driver"; then
    echo "The replacement driver must contain x86_64 code." >&2
    exit 1
fi

case "$stage" in
    "$base"|"$base"/*)
        echo "Choose a stage directory outside the Wine installation." >&2
        exit 1
        ;;
esac

# Wine looks beside the loaded ntdll.so before searching WINEDLLPATH.
# Copy the loader and ntdll so Wine resolves its Unix driver in the stage.
mkdir "$stage"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/bin" "$stage/$unix_dir"
for path in "$base"/*; do
    case ${path##*/} in
        bin|lib) ;;
        *) ln -s "$path" "$stage/" ;;
    esac
done
for path in "$base"/bin/*; do
    [[ ${path##*/} == wine ]] || ln -s "$path" "$stage/bin/"
done
for path in "$base"/lib/*; do
    [[ ${path##*/} == wine ]] || ln -s "$path" "$stage/lib/"
done
for path in "$base"/lib/wine/*; do
    [[ ${path##*/} == x86_64-unix ]] || ln -s "$path" "$stage/lib/wine/"
done
for path in "$base/$unix_dir"/*; do
    case ${path##*/} in
        wine|ntdll.so) cp -p "$path" "$stage/$unix_dir/" ;;
        winecoreaudio.so) cp "$driver" "$stage/$unix_dir/winecoreaudio.so" ;;
        *) ln -s "$path" "$stage/$unix_dir/" ;;
    esac
done
codesign --force --sign - "$stage/$unix_dir/winecoreaudio.so"

cat > "$stage/bin/wine" <<'LAUNCHER'
#!/bin/bash
set -e
root=$(cd "$(dirname "$0")/.." && pwd -P)
export WINELOADER="$root/lib/wine/x86_64-unix/wine"
export WINESERVER="${WINESERVER:-$root/bin/wineserver}"
exec "$WINELOADER" "$@"
LAUNCHER
chmod +x "$stage/bin/wine"
trap - EXIT
