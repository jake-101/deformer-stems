#!/usr/bin/env bash
# Build the Rust GPUI binary in release mode and package dist/DeFormer.app.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="DeFormer"
DIST_DIR="$ROOT/dist"
APP_BUNDLE="$DIST_DIR/$APP_NAME.app"
CONTENTS_DIR="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

echo "[build-app] Building deformer-app (release)..."
cargo build --release --manifest-path "$ROOT/app/Cargo.toml"

echo "[build-app] Packaging $APP_BUNDLE..."
rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$ROOT/app/target/release/deformer-app" "$MACOS_DIR/deformer-app"
chmod 755 "$MACOS_DIR/deformer-app"

cat > "$CONTENTS_DIR/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleDisplayName</key>
	<string>DeFormer Studio</string>
	<key>CFBundleExecutable</key>
	<string>deformer-app</string>
	<key>CFBundleIconFile</key>
	<string>AppIcon</string>
	<key>CFBundleIdentifier</key>
	<string>com.deformer.stems.studio</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>DeFormer Studio</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>0.1.0</string>
	<key>CFBundleVersion</key>
	<string>0.1.0</string>
	<key>LSMinimumSystemVersion</key>
	<string>13.0</string>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSPrincipalClass</key>
	<string>NSApplication</string>
</dict>
</plist>
PLIST

# Generate a polished .icns from the stdlib Python icon generator (no extra deps).
ICON_TMP="$(mktemp -d "${TMPDIR:-/tmp}/deformer-icon.XXXXXX")"
ICONSET="$ICON_TMP/AppIcon.iconset"
mkdir -p "$ICONSET"
cleanup() { rm -rf "$ICON_TMP"; }
trap cleanup EXIT

MASTER="$ICONSET/master-1024.png"
python3 "$ROOT/scripts/make_icon.py" "$MASTER"
cp "$MASTER" "$ICONSET/icon_512x512@2x.png"

for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$MASTER" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  if [ "$size" -lt 512 ]; then
    double=$((size * 2))
    sips -z "$double" "$double" "$MASTER" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
  fi
done
rm -f "$MASTER"

if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns "$ICONSET" -o "$RESOURCES_DIR/AppIcon.icns"
else
  echo "[build-app] warning: iconutil not found; skipping .icns generation" >&2
fi

# Help Finder / LaunchServices pick up the refreshed bundle metadata.
touch "$APP_BUNDLE"

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "$APP_BUNDLE" >/dev/null 2>&1 || true
fi

echo "[build-app] Done: $APP_BUNDLE"
echo "[build-app] Launch with: open \"$APP_BUNDLE\""
