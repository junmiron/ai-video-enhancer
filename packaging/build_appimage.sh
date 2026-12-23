#!/usr/bin/env bash
# AI Video Enhancer - Linux AppImage build (run inside WSL or on a Linux box)
#
#   bash packaging/build_appimage.sh
#
# 1) fetch uv (pinned version + sha256)            -> packaging/build/uv
# 2) zip the pure-Python app + assets               -> packaging/build/app.zip
# 3) PyInstaller onefile launcher (python + tkinter, embedded uv, app.zip,
#    requirements-cu132-linux.lock / requirements-cpu-linux.lock)
#                                                   -> dist/launcher-linux/ai-video-enhancer
# 4) AppDir + appimagetool (type 2)                 -> dist/ai-video-enhancer-<ver>-linux-x86_64.AppImage
#
# First run creates ~/.local/share/ai-video-enhancer/_internal (portable Python, pinned
# wheels, app source) and starts the app; models are chosen inside the app.  See
# packaging/launcher.py.
#
# Requirements: python3 3.14 with tkinter (Arch: pacman -S tk; Debian: apt install python3-tk),
# network access.  The PyInstaller build venv lives outside the repo
# (${AIVE_BUILD_VENV:-/tmp/aive-pyi-venv}) and appimagetool is cached in packaging/build/.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
BUILD="$REPO/packaging/build"
PYI_VENV="${AIVE_BUILD_VENV:-/tmp/aive-pyi-venv}"
UV_VERSION="0.13.7"
# sha256 of uv-x86_64-unknown-linux-gnu.tar.gz (the release's .sha256 file)
UV_SHA256="c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83"
APPIMAGE_TOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"

mkdir -p "$BUILD" "$REPO/dist"
ver="$(sed -n 's/^APP_VERSION = "\(.*\)"/\1/p' packaging/launcher.py | head -1)"
echo "== AI Video Enhancer $ver - Linux AppImage =="

# --- 1) uv (linux) ----------------------------------------------------------------
uv="$BUILD/uv"
if [ ! -x "$uv" ] || ! "$uv" --version 2>/dev/null | grep -q "uv $UV_VERSION "; then
    echo "== 1/4 fetching uv $UV_VERSION =="
    tmp="$(mktemp -d)"
    curl -fsSL -o "$tmp/uv.tgz" \
        "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
    got="$(sha256sum "$tmp/uv.tgz" | cut -d' ' -f1)"
    if [ "$got" != "$UV_SHA256" ]; then
        rm -rf "$tmp"
        echo "uv tarball sha256 mismatch: got $got, expected $UV_SHA256" >&2
        exit 1
    fi
    tar -xzf "$tmp/uv.tgz" -C "$tmp"
    install -m 0755 "$tmp/uv-x86_64-unknown-linux-gnu/uv" "$uv"
    rm -rf "$tmp"
fi
"$uv" --version

# --- 2) app.zip -------------------------------------------------------------------
echo "== 2/4 building app.zip =="
python3 packaging/make_app_zip.py

# --- 3) PyInstaller onefile launcher ------------------------------------------------
echo "== 3/4 PyInstaller (onefile launcher) =="
if [ ! -x "$PYI_VENV/bin/pyinstaller" ]; then
    python3 -m venv "$PYI_VENV"
    "$PYI_VENV/bin/pip" install --quiet --upgrade pip pyinstaller
fi
"$PYI_VENV/bin/python" -m PyInstaller packaging/launcher.spec --noconfirm \
    --distpath "$REPO/dist/launcher-linux" --workpath "$BUILD/pyi-work-linux"
bin="$REPO/dist/launcher-linux/ai-video-enhancer"
if [ ! -x "$bin" ]; then
    echo "launcher binary missing at $bin" >&2
    exit 1
fi

# --- 4) AppDir + AppImage ------------------------------------------------------------
echo "== 4/4 AppDir + appimagetool =="
APPDIR="$BUILD/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" \
    "$APPDIR/usr/share/icons/hicolor/256x256/apps" "$APPDIR/usr/share/icons/hicolor/128x128/apps"
install -m 0755 "$bin" "$APPDIR/usr/bin/ai-video-enhancer"
install -m 0755 packaging/appimage/AppRun "$APPDIR/AppRun"
install -m 0644 packaging/appimage/ai-video-enhancer.desktop "$APPDIR/ai-video-enhancer.desktop"
cp "$APPDIR/ai-video-enhancer.desktop" "$APPDIR/usr/share/applications/"
cp assets/ai-video-enhancer-256.png "$APPDIR/ai-video-enhancer.png"
cp assets/ai-video-enhancer-256.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/ai-video-enhancer.png"
cp assets/ai-video-enhancer-128.png "$APPDIR/usr/share/icons/hicolor/128x128/apps/ai-video-enhancer.png"
# top-level symlink so appimagetool finds the icon beside the .desktop file
ln -sf usr/share/icons/hicolor/256x256/apps/ai-video-enhancer.png "$APPDIR/.DirIcon" 2>/dev/null || true

tool="$BUILD/appimagetool"
if [ ! -x "$tool" ]; then
    curl -fsSL -o "$tool" "$APPIMAGE_TOOL_URL"
    chmod +x "$tool"
fi
out="$REPO/dist/ai-video-enhancer-$ver-linux-x86_64.AppImage"
rm -f "$out"
# no FUSE in WSL/containers: let the tool extract itself to a temp dir and run
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tool" "$APPDIR" "$out"
chmod +x "$out"
sha="$(sha256sum "$out" | cut -d' ' -f1)"
mb="$(du -m "$out" | cut -f1)"
echo "$out ($mb MB, sha256 $sha)"
