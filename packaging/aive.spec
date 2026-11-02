# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir spec — AI Video Enhancer (M7 B).

Build from the repo root::

    C:\\Python314\\python.exe -m PyInstaller packaging/aive.spec --noconfirm

Output layout (onedir)::

    dist/ai-video-enhancer/
        ai-video-enhancer.exe      <- windowed GUI entry (run_gui.py)
        _internal/                 <- sys._MEIPASS: python + all binaries/data
            assets/models/manifest.json   (model registry, see aive.models.registry)
            PySide6/Qt/plugins/...        (Qt plugins; QT_PLUGIN_PATH set in run_gui.py)

Notes on collection strategy:
  * torch / torchvision / tensorrt(_libs) / onnxruntime / cv2 / timm are handled by
    community hooks (pyinstaller-hooks-contrib): CUDA DLLs live inside torch/lib,
    TensorRT DLLs inside the tensorrt_libs package (preloaded via ctypes at import).
  * PySide6 has NO hook in this environment, so collect_all() bundles the whole
    package (Qt .pyd modules + Qt DLLs + plugin tree); run_gui.py points Qt at the
    bundled plugins dir before QApplication is created.
  * multiprocessing spawn works frozen: CPython launches children with
    ``exe --multiprocessing-fork`` and PyInstaller's bootloader handles it; the
    worker target (aive.ui.worker.worker_main) is statically importable in-bundle.
  * tools.make_sample_clip is bundled explicitly (hiddenimports): the worker
    generates sample clips IN-PROCESS (frozen exes cannot re-run arbitrary .py),
    which also pulls Pillow along via its hook.
"""
import os
import importlib.metadata as _imd

from PyInstaller.utils.hooks import collect_all, copy_metadata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(SPEC)))  # noqa: F821 - SPEC injected by PyInstaller

# --- PySide6 (no hook available -> collect the whole package) -----------------
pyside_datas, pyside_binaries, pyside_hiddenimports = collect_all("PySide6")

# Vendored SeedVR tree: top-level packages ``common``/``models``/``projects`` use
# absolute imports resolved via ensure_vendor_on_path() at runtime. PyInstaller
# cannot statically analyze them (they are not importable from the entry point),
# so ship the whole vendor directory as data next to _seedvr.
_VENDOR_SRC = os.path.join(REPO, "aive", "stages", "upscale", "_seedvr", "vendor")

# Bundled libraries call importlib.metadata.version()/require_version() at runtime
# (e.g. diffusers checks requests / peft / transformers). In a frozen build those
# lookups raise PackageNotFoundError unless the *.dist-info dirs are shipped.
# Bundle metadata for every installed distribution so no package check can fail.
meta_datas = []
for _dist in sorted(_imd.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
    _name = (_dist.metadata.get("Name") or "").strip()
    if not _name:
        continue
    try:
        meta_datas += copy_metadata(_name)
    except Exception:  # noqa: BLE001 - skip any malformed/edge-case dist-info
        pass

a = Analysis(
    [os.path.join(REPO, "run_gui.py")],
    pathex=[REPO],
    binaries=pyside_binaries,
    datas=pyside_datas + meta_datas + [
        (os.path.join(REPO, "assets"), "assets"),
        (_VENDOR_SRC, os.path.join("aive", "stages", "upscale", "_seedvr", "vendor")),
    ],
    hiddenimports=[
        "rotary_embedding_torch",   # vendored SeedVR: common/distributed/meta_init_utils
        "einops",                  # projects/video_diffusion_sr/infer.py top-level import
        "tqdm",                    # vendor progress bars (not imported app-side)
        # diffusers is imported ONLY by the vendored SeedVR tree, which ships as
        # data — PyInstaller never sees these imports. List every submodule the
        # vendor code references; analysis follows each one's own static graph.
        "diffusers",
        "diffusers.models.attention_processor",
        "diffusers.models.autoencoders.vae",
        "diffusers.models.downsampling",
        "diffusers.models.embeddings",
        "diffusers.models.lora",
        "diffusers.models.modeling_outputs",
        "diffusers.models.normalization",
        "diffusers.models.resnet",
        "diffusers.models.unets.unet_2d_blocks",
        "diffusers.models.upsampling",
        "diffusers.utils",
        "diffusers.utils.accelerate_utils",
        *pyside_hiddenimports,
        "torchgen",               # imported by torch at runtime
        "tools.make_sample_clip",  # in-process sample-clip generation (aive.ui.worker)
        # NOTE: vendored SeedVR top-level modules (common/models/projects) are NOT
        # listed as hiddenimports — they use absolute imports resolved dynamically via
        # ensure_vendor_on_path(), and non-namespaced names could confuse analysis.
        # The whole vendor tree is shipped as data above, which guarantees runtime
        # availability through sys.path + FileFinder (verified works frozen).
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib"],  # never imported; keep the bundle lean
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ai-video-enhancer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # GUI-only app (user requirement); logs go to %APPDATA%\ai-video-enhancer\logs\aive.log
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ai-video-enhancer",
)
