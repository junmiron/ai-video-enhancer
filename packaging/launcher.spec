# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec — AI Video Enhancer launcher / first-run setup (onefile, small).

Build on Windows::

    powershell -ExecutionPolicy Bypass -File packaging\\build_launcher.ps1

Build on Linux (inside WSL or a Linux box; produces the AppImage payload)::

    bash packaging/build_appimage.sh

Outputs:

    Windows: dist/launcher/ai-video-enhancer.exe      - one ~28 MB exe
    Linux:   dist/launcher-linux/ai-video-enhancer    - one ~30 MB ELF (packed into the AppImage)

both embed: python runtime + tkinter, uv (uv.exe / uv), app.zip, the two wheel-set
lock files (requirements-{cu132,cpu}[-linux].lock).

First run creates ``_internal/`` (portable python, pinned wheels, app source) at the
runtime dir and then starts the app with ``--first-run``: next to the exe on Windows,
``~/.local/share/ai-video-enhancer`` on Linux (the AppImage mount is read-only).
The heavy PyInstaller onedir bundle (packaging/aive.spec) remains available as an
offline alternative.
"""
import sys
from pathlib import Path

HERE = Path(SPECPATH)  # noqa: F821 - injected by PyInstaller
BUILD = HERE / "build"
IS_WIN = sys.platform == "win32"
SUFFIX = "" if IS_WIN else "-linux"

datas = [
    (str(BUILD / ("uv.exe" if IS_WIN else "uv")), "."),
    (str(BUILD / "app.zip"), "."),
    (str(HERE / f"requirements-cu132{SUFFIX}.lock"), "."),
    (str(HERE / f"requirements-cpu{SUFFIX}.lock"), "."),
]

a = Analysis(
    [str(HERE / "launcher.py")],
    pathex=[str(HERE)],
    binaries=[],
    datas=datas,
    hiddenimports=["tkinter", "tkinter.ttk", "tkinter.scrolledtext"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "numpy", "scipy", "pandas", "matplotlib", "PIL", "cv2", "torch", "torchvision",
        "PySide6", "tensorrt", "onnx", "onnxruntime", "diffusers", "transformers",
        "sklearn", "pytest", "setuptools", "pip",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ai-video-enhancer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # windowed: Tk setup window; no console window
)
