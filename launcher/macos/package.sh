#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 || ! -d "$1" ]]; then
    echo "Usage: $0 <existing output directory outside the repository>" >&2
    exit 2
fi

launcher="$(cd "$(dirname "$0")" && pwd -P)"
output="$(cd "$1" && pwd -P)"
target="${METALVI_LAUNCHER_TARGET_DIR:-$HOME/Library/Caches/MetalVI Launcher/cargo}"

outside_source_tree() {
    local path="$1"
    while [[ "$path" != / ]]; do
        if [[ -f "$path/.victory-root" ]]; then
            echo "Choose a directory outside the MetalVI repository: $1" >&2
            return 1
        fi
        path="$(dirname "$path")"
    done
}

outside_source_tree "$output"
if [[ "$target" != /* ]]; then
    echo "METALVI_LAUNCHER_TARGET_DIR must be an absolute path." >&2
    exit 2
fi
outside_source_tree "$target"
mkdir -p "$target"
target="$(cd "$target" && pwd -P)"
outside_source_tree "$target"

app="$output/MetalVI Launcher.app"
if [[ -e "$app" || -L "$app" ]]; then
    echo "Application already exists. Choose a new output directory: $app" >&2
    exit 2
fi

cd "$launcher"
CARGO_TARGET_DIR="$target" cargo build --locked --release --target aarch64-apple-darwin
stage="$(mktemp -d "$output/.launcher-package.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
bundle="$stage/MetalVI Launcher.app"
mkdir -p "$bundle/Contents/MacOS"
install -m 755 "$target/aarch64-apple-darwin/release/metalvi-launcher" "$bundle/Contents/MacOS/metalvi-launcher"
# The Direct MSL warm-up's compile stage runs this copy first (`runtime::Paths::dmsl_compiler`).
mkdir -p "$bundle/Contents/Resources"
install -m 644 "$launcher/../../scripts/macos/compile_dmsl_air.py" "$bundle/Contents/Resources/compile_dmsl_air.py"
cat > "$bundle/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
    <key>CFBundleDisplayName</key>
    <string>MetalVI Launcher</string>
    <key>CFBundleExecutable</key>
    <string>metalvi-launcher</string>
    <key>CFBundleIdentifier</key>
    <string>dev.metalvi.launcher</string>
    <key>CFBundleName</key>
    <string>MetalVI Launcher</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

/usr/bin/codesign --force --sign - "$bundle"
/usr/bin/codesign --verify --strict "$bundle"
mv "$bundle" "$app"
printf '%s\n' "$app"
