#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 <window_title> <output_png> [--timeout-secs 6] [--find-only]" >&2
}

if [[ $# -lt 2 || -z "$1" || -z "$2" ]]; then
    usage
    exit 2
fi
title="$1"
out="$2"
shift 2
timeout=6
find_only=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --timeout-secs)
            if [[ ! "${2:-}" =~ ^(0|[1-9][0-9]*)$ ]]; then
                usage
                exit 2
            fi
            timeout="$2"
            shift 2
            ;;
        --find-only)
            find_only=1
            shift
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
bin_dir="${METALVI_RUNTIME_DIR:-$HOME/metalvi-runtime}/bin"
helper="$bin_dir/window-id"
source="$(cat "$script_dir/window-id.m")"
source_hash="$(printf '%s\n' "$source" | shasum -a 256)"
source_hash="${source_hash%% *}"
cached_hash=""
if [[ -x "$helper" ]]; then
    cached_hash="$("$helper" --source-hash)" || cached_hash=""
fi
if [[ "$cached_hash" != "$source_hash" ]]; then
    mkdir -p "$bin_dir"
    (
        stage="$(mktemp -d "$bin_dir/.window-id.XXXXXX")"
        trap 'rm -rf "$stage"' EXIT
        printf '%s\n' "$source" | /usr/bin/clang -x objective-c -fobjc-arc \
            "-DWINDOW_ID_SOURCE_HASH=\"$source_hash\"" -framework CoreGraphics -framework Foundation \
            -o "$stage/window-id" -
        mv -f "$stage/window-id" "$helper"
    )
fi

deadline=$((SECONDS + timeout))
while true; do
    if wid="$("$helper" "$source_hash" "$title")"; then
        break
    else
        status=$?
    fi
    if [[ "$status" != 1 ]]; then
        exit "$status"
    fi
    if (( SECONDS >= deadline )); then
        echo "capture-window: no on-screen window titled '$title' after ${timeout}s. Check the title and Screen Recording permission." >&2
        exit 1
    fi
    sleep 0.2
done

if [[ "$find_only" == 1 ]]; then
    printf '%s\n' "$wid"
else
    [[ "$out" == /* ]] || out="$PWD/$out"
    screencapture -x -o -l "$wid" "$out"
fi
