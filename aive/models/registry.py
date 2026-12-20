"""Model registry: manifest-driven model metadata.

Adding a new model = adding a manifest entry (+ adapter class where the
architecture is not covered by an existing loader). This is how the app stays
"latest" without pipeline changes (design.md §5.5).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelInfo:
    name: str
    task: str  # sr | fi | restore | depth
    version: str
    urls: list[str] = field(default_factory=list)
    sha256: str | None = None
    min_vram_gb: float = 0.0
    size_bytes: int = 0  # approx download size, filled by tools/fetch_model_sizes.py (0 = unknown)
    backends: dict = field(default_factory=lambda: {"cuda": True, "tensorrt": False})
    license: str = ""
    recommended_for: str = ""
    notes: str = ""
    experimental: bool = False  # listed in the UI but not part of the stable pipeline
    kind: str = "frame"  # frame (per-frame CNN SR) | clip (temporal diffusion SR, e.g. SeedVR2)
    extract_member: str | None = None  # if set, the download is an archive; this member becomes the weights file
    extract_members: dict[str, str] | None = None  # multi-file bundles: {archive member: output filename}; download_model returns the directory
    files: list[dict] | None = None  # multi-file models: [{url, sha256, name}]; each is downloaded separately into the cache dir; download_model returns the directory
    bundled: str | None = None  # personal-use local model file (path relative to assets/models/); copied into cache instead of downloaded


def default_manifest_path() -> Path:
    # Packaged (PyInstaller onedir, M7 B): assets/ ships next to the executable
    # (or inside _MEIPASS when bundled as data). Dev checkout: repo-relative.
    if getattr(sys, "frozen", False):
        candidates = []
        meipass = getattr(sys, "_MEIPASS", None)
        for base in (Path(sys.executable).resolve().parent, Path(meipass) if meipass else None):
            if base is not None:
                candidates.append(base / "assets" / "models" / "manifest.json")
        for c in candidates:
            if c.exists():
                return c
    return Path(__file__).resolve().parent.parent.parent / "assets" / "models" / "manifest.json"


def bundled_source_path(info: "ModelInfo") -> Path | None:
    """Local path of a ``bundled`` model file (relative to assets/models/), or None."""
    if not info.bundled:
        return None
    p = (default_manifest_path().parent / info.bundled).resolve()
    return p if p.exists() else None


def load_manifest(path: str | Path | None = None) -> dict[str, ModelInfo]:
    p = Path(path) if path else default_manifest_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    models: dict[str, ModelInfo] = {}
    for entry in data.get("models", []):
        info = ModelInfo(**entry)
        models[info.name] = info
    return models


def get_model(name: str, task: str | None = None, path: str | Path | None = None) -> ModelInfo:
    models = load_manifest(path)
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Known: {sorted(models)}")
    info = models[name]
    if task is not None and info.task != task:
        raise ValueError(f"Model '{name}' has task '{info.task}', expected '{task}'")
    return info


def list_models(task: str | None = None, path: str | Path | None = None) -> list[ModelInfo]:
    """All registered models (optionally filtered by task), sorted for UI display."""
    items = sorted(load_manifest(path).values(), key=lambda m: (m.task, m.name))
    if task is not None:
        items = [m for m in items if m.task == task]
    return items
