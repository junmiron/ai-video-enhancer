"""Tests for the model chooser dialog and the launcher/setup helpers.

* ``aive/ui/model_chooser_model.py`` — pure grouping/size/bundle logic (no Qt).
* ``aive/ui/model_chooser.py`` — the Qt dialog (offscreen), driven through its
  public selection / progress / done methods.
* ``packaging/launcher.py`` — GPU gate, stamp handling, purge.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from aive.models.registry import list_models
from aive.ui.model_chooser_model import (
    MODEL_BUNDLES,
    TASK_ORDER,
    bundle_names,
    default_selection,
    format_size,
    group_models,
    selection_total,
)

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- pure logic


def test_format_size():
    assert format_size(0) == "size n/a"
    assert format_size(None) == "size n/a"
    assert format_size(5 * 2**30 + 2**29) == "5.5 GB"
    assert format_size(64 * 2**20) == "64 MB"
    assert format_size(2048) == "2 KB"


def test_manifest_has_download_sizes():
    # engine-backed models (engines/ venvs) are installed by engines/setup_engines.py and are
    # not offered in the download chooser, so their sizes (e.g. TaoMate 148 GB) are not bounded here
    models = [m for m in list_models() if m.kind not in ("engine", "engine_file")]
    with_size = [m for m in models if m.size_bytes > 0]
    assert len(with_size) >= 25, "tools/fetch_model_sizes.py should have filled size_bytes"
    assert all(0 <= m.size_bytes < 40 * 2**30 for m in models)


def test_group_models_orders_tasks_and_keeps_every_model():
    models = list_models()
    groups = group_models(models)
    present = [t for t in TASK_ORDER if any(m.task == t for m in models)]
    assert [t for t, _title, _items in groups][: len(present)] == present
    titles = {t: title for t, title, _ in groups}
    assert titles["sr"] == "Upscale (super-resolution)"
    assert titles["face"] == "Face restoration"
    names = [m.name for _t, _title, items in groups for m in items]
    assert sorted(names) == sorted(m.name for m in models)


def test_bundles_only_reference_manifest_models():
    avail = {m.name for m in list_models()}
    for key in MODEL_BUNDLES:
        names = bundle_names(key, avail)
        assert names, f"bundle {key} resolved to nothing"
        assert set(names) <= avail
    assert "bogus" not in MODEL_BUNDLES and bundle_names("nope", avail) == []


def test_default_selection_is_anime_pack_minus_cached():
    models = list_models()
    sel = default_selection(models, cached=set())
    assert {"shufflecugan_x2", "rife_425", "scunet", "deepdeband_f", "limbo_v2"} <= set(sel)
    sel2 = default_selection(models, cached={"rife_425", "scunet"})
    assert "rife_425" not in sel2 and "scunet" not in sel2
    assert "shufflecugan_x2" in sel2


def test_selection_total_sums_sizes():
    models = list_models()
    by_name = {m.name: m for m in models}
    count, total = selection_total(by_name, ["film", "codeformer", "does_not_exist"])
    assert count == 2
    assert total == by_name["film"].size_bytes + by_name["codeformer"].size_bytes
    assert selection_total(by_name, []) == (0, 0)


# --------------------------------------------------------------------------- Qt dialog

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_dialog_defaults_bundles_and_download_flow(qapp):
    from aive.ui.model_chooser import ModelChooserDialog

    models = list_models()
    dlg = ModelChooserDialog(models=models, cached=set())
    try:
        sel = dlg.selected()
        assert "shufflecugan_x2" in sel and "rife_425" in sel

        dlg._tick_bundle("face")
        assert {"face_yunet", "codeformer"} <= set(dlg.selected())

        dlg._select_none()
        assert dlg.selected() == [] and not dlg._download_btn.isEnabled()
        dlg._select_all()
        assert len(dlg.selected()) == len(models)

        requested: list[list[str]] = []
        dlg.download_requested.connect(lambda names: requested.append(list(names)))
        dlg._select_none()
        dlg._tick_bundle("face")
        dlg._on_download()
        assert requested and sorted(requested[0]) == ["codeformer", "face_yunet"]
        assert not dlg._close_btn.isHidden() and not dlg._close_btn.isEnabled()

        dlg.set_progress("codeformer", 0.4)
        assert not dlg._bars["codeformer"].isHidden() and dlg._bars["codeformer"].value() == 40
        dlg.set_done("face_yunet", True)
        dlg.set_done("codeformer", False, "network down")
        assert dlg._close_btn.isEnabled()
        assert "codeformer" not in dlg._cached and "face_yunet" in dlg._cached
        assert "failed" in dlg._status["codeformer"].text()
        assert "downloaded" in dlg._status["face_yunet"].text()
    finally:
        dlg.deleteLater()


def test_dialog_cached_models_are_preselected_and_locked(qapp):
    from aive.ui.model_chooser import ModelChooserDialog

    models = list_models()
    dlg = ModelChooserDialog(models=models, cached={"rife_425"})
    try:
        cb = dlg._checks["rife_425"]
        assert cb.isChecked() and not cb.isEnabled()
        assert "downloaded" in cb.text()
        # default anime-pack selection skips the cached model
        assert "rife_425" not in dlg.selected()
        assert "shufflecugan_x2" in dlg.selected()
    finally:
        dlg.deleteLater()


# --------------------------------------------------------------------------- launcher


def _load_launcher():
    spec = importlib.util.spec_from_file_location("aive_launcher", ROOT / "packaging" / "launcher.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_choose_lock_gpu_gate():
    L = _load_launcher()
    assert L.choose_lock(None) == "cpu"
    assert L.choose_lock({"name": "RTX 5090", "driver": "581.23", "driver_major": 581}) == "cu132"
    assert L.choose_lock({"name": "RTX 3060", "driver": "580.1", "driver_major": 580}) == "cu132"
    with pytest.raises(L.DriverTooOld, match="too old"):
        L.choose_lock({"name": "RTX 2080", "driver": "530.10", "driver_major": 530})
    # forced values win (used by tests / overrides)
    assert L.choose_lock({"name": "x", "driver": "530.0", "driver_major": 530}, forced="cpu") == "cpu"
    assert L.choose_lock(None, forced="cu132") == "cu132"


def test_probe_gpu_shape():
    L = _load_launcher()
    gpu = L.probe_gpu()
    if gpu is None:
        pytest.skip("nvidia-smi not available on this machine")
    assert gpu["name"] and gpu["driver"]
    assert isinstance(gpu["driver_major"], int) and gpu["driver_major"] >= 500
    assert gpu["vram_gb"] > 0


def test_stamp_and_purge(tmp_path):
    L = _load_launcher()
    internal = tmp_path / "_internal"
    p = L.paths(internal)
    assert L.read_stamp(internal) is None

    # a stamp without the runtime is not "provisioned"
    internal.mkdir(parents=True)
    p["stamp"].write_text('{"lock": "cu132"}', encoding="utf-8")
    assert L.read_stamp(internal) is None

    (p["app"]).mkdir(parents=True)
    (p["app"] / "run_gui.py").write_text("print('app')\n", encoding="utf-8")
    (p["venv"] / "Scripts").mkdir(parents=True)
    p["venv_python"].write_text("", encoding="utf-8")
    (p["python_dir"]).mkdir()
    assert L.read_stamp(internal) == {"lock": "cu132"}

    L.purge(internal)
    assert not p["stamp"].exists() and not p["venv"].exists() and not p["app"].exists()
    assert p["python_dir"].exists(), "purge must keep the portable python + uv cache"
    assert L.read_stamp(internal) is None


def test_find_managed_python_only_uses_internal_python(tmp_path):
    L = _load_launcher()
    assert L.find_managed_python(tmp_path / "missing") is None
    d = tmp_path / "python" / "cpython-3.14.10-windows-x86_64-none"
    d.mkdir(parents=True)
    assert L.find_managed_python(tmp_path / "python") is None  # no python.exe yet
    exe = d / "python.exe"
    exe.write_text("", encoding="utf-8")
    assert L.find_managed_python(tmp_path / "python") == str(exe)


def test_app_source_stale_detects_changed_app_zip(tmp_path, monkeypatch):
    """A new launcher exe must refresh _internal\app when its embedded app.zip changed."""
    L = _load_launcher()
    internal = tmp_path / "_internal"
    p = L.paths(internal)
    p["app"].mkdir(parents=True)
    res = tmp_path / "res"
    res.mkdir()
    app_zip = res / "app.zip"
    app_zip.write_bytes(b"v1")
    monkeypatch.setenv("AIVE_LAUNCHER_RES", str(res))

    assert L.app_source_stale(internal) is True  # nothing provisioned yet
    (p["app"] / ".app_zip_sha256").write_text(L.sha256_file(app_zip) + "\n", encoding="utf-8")
    assert L.app_source_stale(internal) is False
    app_zip.write_bytes(b"v2")  # e.g. a newer launcher exe
    assert L.app_source_stale(internal) is True


def test_launcher_resources_and_locks_present():
    L = _load_launcher()
    for name in ("requirements-cu132.lock", "requirements-cpu.lock"):
        path = ROOT / "packaging" / name
        assert path.exists() and path.stat().st_size > 500
    cu = (ROOT / "packaging" / "requirements-cu132.lock").read_text(encoding="utf-8")
    cpu = (ROOT / "packaging" / "requirements-cpu.lock").read_text(encoding="utf-8")
    assert "torch==2.12.1+cu132" in cu and "tensorrt==" in cu
    assert "torch==2.12.1+cpu" in cpu
    assert "tensorrt" not in cpu and "+cu1" not in cpu, "CPU lock must not contain CUDA packages"
    assert L.LOCK_FILES == {"cu132": "requirements-cu132.lock", "cpu": "requirements-cpu.lock"}
