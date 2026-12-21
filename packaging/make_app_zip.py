"""Build packaging/build/app.zip — the pure-Python app shipped inside the launcher.

Contents: aive/ (Python sources + vendored archs/configs), run_gui.py, assets/
(manifest.json and any small bundled detector files).  Excluded: __pycache__, *.pyc,
assets/models/bundled/ (personal local weights).
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "packaging" / "build" / "app.zip"

SKIP_SUFFIXES = {".pyc", ".pyo", ".pdb", ".orig"}
SKIP_DIRS = {"__pycache__", ".mypy_cache", ".pytest_cache"}


def _skip(rel: Path) -> bool:
    parts = rel.parts
    if any(p in SKIP_DIRS for p in parts):
        return True
    if rel.suffix.lower() in SKIP_SUFFIXES:
        return True
    s = rel.as_posix()
    if s.startswith("assets/models/bundled/"):
        return True  # personal-use local weights, never shipped
    return False


def _add_tree(zf: zipfile.ZipFile, base: Path, prefix: str = "") -> int:
    n = 0
    for p in sorted(base.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(base)
        if _skip(rel):
            continue
        zf.write(p, (Path(prefix) / rel).as_posix() if prefix else rel.as_posix())
        n += 1
    return n


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".zip.tmp")
    total = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        total += _add_tree(zf, ROOT / "aive", "aive")
        zf.write(ROOT / "run_gui.py", "run_gui.py")
        total += 1
        total += _add_tree(zf, ROOT / "assets", "assets")
        for extra in ("README.md", "pyproject.toml"):
            p = ROOT / extra
            if p.exists():
                zf.write(p, extra)
        # engine installer + adapters (no venvs/weights: engines/setup_engines.py creates those)
        for name in ("setup_engines.py", "README.md"):
            p = ROOT / "engines" / name
            if p.exists():
                zf.write(p, f"engines/{name}")
                total += 1
        helpers = ROOT / "engines" / "helpers"
        if helpers.exists():
            total += _add_tree(zf, helpers, "engines/helpers")
    tmp.replace(OUT)
    size_mb = OUT.stat().st_size / 2**20
    print(f"app.zip: {total} files, {size_mb:.2f} MB -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
