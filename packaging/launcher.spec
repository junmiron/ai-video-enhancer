# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec — AI Video Enhancer launcher / first-run setup (onefile, small).

Build with::

    powershell -ExecutionPolicy Bypass -File packaging\\build_launcher.ps1

(that script fetches uv.exe into packaging/build/, builds packaging/build/app.zip
from the repo, then runs this spec).  Output:

    dist/launcher/ai-video-enhancer.exe   - one ~50 MB exe:
        python runtime + tkinter
        embedded data: uv.exe, app.zip, requirements-cu132.lock, requirements-cpu.lock

First run creates ``_internal\\`` next to the exe (portable python, pinned wheels,
app source) and then starts the app with ``--first-run``.  The heavy PyInstaller
onedir bundle (packaging/aive.spec) remains available as an offline alternative.
"""
from pathlib import Path

HERE = Path(SPECPATH)  # noqa: F821 - injected by PyInstaller
BUILD = HERE / "build"

datas = [
    (str(BUILD / "uv.exe"), "."),
    (str(BUILD / "app.zip"), "."),
    (str(HERE / "requirements-cu132.lock"), "."),
    (str(HERE / "requirements-cpu.lock"), "."),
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
