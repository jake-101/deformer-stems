#!/usr/bin/env bash
# Build DeFormer.app and package public release artifacts (.zip + .dmg + SHA256SUMS).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="0.1.0"
DIST_DIR="$ROOT/dist"
APP_BUNDLE="$DIST_DIR/DeFormer.app"

"$ROOT/scripts/build-app.sh"

if [ ! -d "$APP_BUNDLE" ]; then
  echo "[package-release] error: $APP_BUNDLE was not created" >&2
  exit 1
fi

ARCH="$(uname -m)"
[ "$ARCH" = "arm64" ] || echo "[package-release] warning: building on $ARCH (expected arm64)" >&2

ZIP_NAME="DeFormer-Studio-v${VERSION}-macos-${ARCH}.zip"
DMG_NAME="DeFormer-Studio-v${VERSION}-macos-${ARCH}.dmg"
ZIP_PATH="$DIST_DIR/$ZIP_NAME"
DMG_PATH="$DIST_DIR/$DMG_NAME"
SUMS_PATH="$DIST_DIR/SHA256SUMS.txt"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/deformer-release.XXXXXX")"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

echo "[package-release] Creating $ZIP_NAME..."
rm -f "$ZIP_PATH"
(cd "$DIST_DIR" && ditto -c -k --sequesterRsrc --keepParent "DeFormer.app" "$ZIP_PATH")

echo "[package-release] Creating $DMG_NAME..."
DMG_STAGE="$TMP_DIR/dmg"
mkdir -p "$DMG_STAGE"
ditto "$APP_BUNDLE" "$DMG_STAGE/DeFormer.app"
ln -s /Applications "$DMG_STAGE/Applications"
rm -f "$DMG_PATH"
hdiutil create \
  -volname "DeFormer Studio v${VERSION}" \
  -srcfolder "$DMG_STAGE" \
  -ov \
  -format UDZO \
  -imagekey zlib-level=9 \
  "$DMG_PATH" >/dev/null

echo "[package-release] Writing $SUMS_PATH..."
(
  cd "$DIST_DIR"
  shasum -a 256 "$ZIP_NAME" "$DMG_NAME" > "$SUMS_PATH"
)

echo "[package-release] Release artifacts:"
ls -lh "$ZIP_PATH" "$DMG_PATH" "$SUMS_PATH"
cat "$SUMS_PATH"
