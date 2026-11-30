#!/usr/bin/env bash
# Build a Linux AppImage of the rPPG desktop app.
#
#   scripts/build_appimage.sh            -> dist/rPPG-<version>-<arch>.AppImage
#
# Steps: PyInstaller one-folder build -> AppDir (AppRun, .desktop, icon) -> appimagetool.
# appimagetool is not downloaded automatically: put it at build/tools/appimagetool
# (https://github.com/AppImage/appimagetool/releases, file appimagetool-<arch>.AppImage)
# or have `appimagetool` on PATH.
# The AppImage runs on distros with the same or a newer glibc than the build machine.

set -euo pipefail
cd "$(dirname "$0")/.."

ARCH=$(uname -m)
VERSION=$(uv run python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
OUT="dist/rPPG-${VERSION}-${ARCH}.AppImage"
APPDIR=build/AppDir

if [[ -x build/tools/appimagetool ]]; then
    APPIMAGETOOL=build/tools/appimagetool
elif command -v appimagetool >/dev/null; then
    APPIMAGETOOL=$(command -v appimagetool)
else
    echo "appimagetool not found. Download appimagetool-${ARCH}.AppImage from" >&2
    echo "  https://github.com/AppImage/appimagetool/releases/tag/continuous" >&2
    echo "save it as build/tools/appimagetool and make it executable (chmod +x)." >&2
    exit 1
fi

echo "==> face model"
uv run python -c "from rppg.roi import ensure_model; print(ensure_model())"

echo "==> PyInstaller"
uv run pyinstaller --noconfirm --clean --log-level WARN \
    --distpath build/pyinstaller-dist --workpath build/pyinstaller-work packaging/rppg.spec

echo "==> AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a build/pyinstaller-dist/rppg "$APPDIR/usr/lib/rppg"
cp packaging/rppg.desktop "$APPDIR/rppg.desktop"
cp packaging/rppg.desktop "$APPDIR/usr/share/applications/rppg.desktop"
cp packaging/rppg.png "$APPDIR/rppg.png"
cp packaging/rppg.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/rppg.png"
ln -sf rppg.png "$APPDIR/.DirIcon"
cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/rppg/rppg" "$@"
APPRUN
chmod +x "$APPDIR/AppRun"

echo "==> appimagetool"
mkdir -p dist
ARCH="$ARCH" "$APPIMAGETOOL" --no-appstream "$APPDIR" "$OUT"

echo "==> done: $OUT ($(du -h "$OUT" | cut -f1))"
