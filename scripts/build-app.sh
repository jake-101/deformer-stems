#!/usr/bin/env bash
# Build the Rust GPUI binary in release mode and package dist/DeFormer.app.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="DeFormer"
VERSION="0.1.0"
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

cat > "$CONTENTS_DIR/Info.plist" <<PLIST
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
	<string>${VERSION}</string>
	<key>CFBundleVersion</key>
	<string>${VERSION}</string>
	<key>LSMinimumSystemVersion</key>
	<string>13.0</string>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSPrincipalClass</key>
	<string>NSApplication</string>
</dict>
</plist>
PLIST

# Build the native macOS .icns from the committed 1024x1024 squircle icon.
ICON_SOURCE="$ROOT/app/assets/AppIcon-1024.png"
if [ ! -f "$ICON_SOURCE" ]; then
  echo "[build-app] error: missing custom icon at $ICON_SOURCE" >&2
  exit 1
fi

ICON_TMP="$(mktemp -d "${TMPDIR:-/tmp}/deformer-icon.XXXXXX")"
ICONSET="$ICON_TMP/AppIcon.iconset"
mkdir -p "$ICONSET"
cleanup() { rm -rf "$ICON_TMP"; }
trap cleanup EXIT

MASTER="$ICON_TMP/master-1024.png"
cp "$ICON_SOURCE" "$MASTER"
cp "$MASTER" "$ICONSET/icon_512x512@2x.png"

for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$MASTER" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  if [ "$size" -lt 512 ]; then
    double=$((size * 2))
    sips -z "$double" "$double" "$MASTER" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
  fi
done

if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns "$ICONSET" -o "$RESOURCES_DIR/AppIcon.icns"
else
  echo "[build-app] warning: iconutil not found; skipping .icns generation" >&2
fi

# ---------------------------------------------------------------------------
# Self-contained MLX-only runtime (zero PyTorch, zero Homebrew on the user Mac)
# ---------------------------------------------------------------------------

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] || [ ! -x "$UV_BIN" ]; then
  echo "[build-app] error: uv is required to bundle the standalone runtime" >&2
  exit 1
fi

echo "[build-app] Bundling uv + lean MLX-only backend into Resources..."
mkdir -p "$RESOURCES_DIR/bin"
cp -L "$UV_BIN" "$RESOURCES_DIR/bin/uv"
chmod 755 "$RESOURCES_DIR/bin/uv"

BACKEND_DIR="$RESOURCES_DIR/backend"
rm -rf "$BACKEND_DIR"
mkdir -p "$BACKEND_DIR/src"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$ROOT/src/deformer_stems/" "$BACKEND_DIR/src/deformer_stems/"

cat > "$BACKEND_DIR/pyproject.toml" <<'PYPROJECT'
[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[project]
name = "deformer-stems"
version = "0.1.0"
description = "Standalone Apple MLX DeFormer 12-stem runtime for DeFormer Studio"
requires-python = ">=3.12,<3.13"
dependencies = [
    "mlx>=0.22",
    "numpy>=1.24",
    "soundfile>=0.12",
]

[project.scripts]
deformer-stems = "deformer_stems.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src/deformer_stems"]
PYPROJECT

# Lock the tiny dependency set so `uv run --frozen` never writes into the app bundle.
echo "[build-app] Resolving lean MLX runtime lockfile..."
uv lock --project "$BACKEND_DIR" >/dev/null

# Include license/attribution alongside the runtime resources.
cp "$ROOT/LICENSE" "$RESOURCES_DIR/LICENSE" 2>/dev/null || true

# Help Finder / LaunchServices pick up the refreshed bundle metadata.
touch "$APP_BUNDLE"

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "$APP_BUNDLE" >/dev/null 2>&1 || true
fi

echo "[build-app] Done: $APP_BUNDLE"
echo "[build-app] Launch with: open \"$APP_BUNDLE\""
