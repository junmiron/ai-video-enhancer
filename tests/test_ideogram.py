"""Ideogram 4.6 dev AI image edit: settings → config → image pipeline, helper command,
the helper runner (fake process), the UI group/gating and the image preview page."""
from __future__ import annotations

import dataclasses
import io
import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from aive.config import Settings  # noqa: E402
from aive.core.orchestrator import PipelineConfig  # noqa: E402
from aive.stages import ideogram as ig  # noqa: E402


# -- settings / config -------------------------------------------------------------


def test_ideogram_settings_defaults_and_pipeline_flow():
    s = Settings()
    assert s.ideogram_enabled is False and s.ideogram_variant == "fp8" and s.ideogram_steps == 12
    assert s.ideogram_seed == 0 and s.ideogram_snapback is True and s.ideogram_prompt == ""
    cfg = PipelineConfig.from_settings(
        Settings(ideogram_enabled=True, ideogram_prompt="make the sky a sunset, keep the rest",
                 ideogram_variant="nf4", ideogram_steps=8, ideogram_seed=5, ideogram_snapback=False)
    )
    assert cfg.ideogram_enabled is True
    assert cfg.ideogram_prompt == "make the sky a sunset, keep the rest"
    assert cfg.ideogram_variant == "nf4" and cfg.ideogram_steps == 8
    assert cfg.ideogram_seed == 5 and cfg.ideogram_snapback is False
    # image-only edit: never invalidates the video pipeline's content fingerprint (resume)
    base = PipelineConfig()
    assert base.content_fingerprint() == cfg.content_fingerprint()


def test_ideogram_installed_and_hint(tmp_path, monkeypatch):
    vp = tmp_path / "venv_ideogram" / "Scripts" / "python.exe"
    app = tmp_path / "apps" / "ideogram"
    monkeypatch.setattr(ig, "engine_python", lambda _e: vp)
    monkeypatch.setattr(ig, "engine_app_dir", lambda _e: app)
    assert ig.ideogram_installed("fp8") is False
    hint = ig.ideogram_hint("fp8")
    assert "ideogram-ai/Ideogram-4.6-dev-fp8" in hint and "hf auth login" in hint
    assert "setup_engines.py ideogram" in hint
    assert "Ideogram-4.6-dev-nf4" in ig.ideogram_hint("nf4")

    vp.parent.mkdir(parents=True)
    vp.write_bytes(b"")
    (vp.parent.parent / "Lib" / "site-packages" / "ideogram4").mkdir(parents=True)
    for sub in ("transformer", "text_encoder", "vae"):
        (app / "fp8" / sub).mkdir(parents=True)
    assert ig.ideogram_installed("fp8") is True
    assert ig.ideogram_installed("nf4") is False


def test_ideogram_command_and_validation(tmp_path, monkeypatch):
    vp = tmp_path / "venv_ideogram" / "Scripts" / "python.exe"
    app = tmp_path / "apps" / "ideogram"
    monkeypatch.setattr(ig, "engine_python", lambda _e: vp)
    monkeypatch.setattr(ig, "engine_app_dir", lambda _e: app)
    cmd = ig.build_ideogram_command(tmp_path / "in.png", tmp_path / "out.png", "make it blue",
                                    variant="nf4", steps=8, seed=7, snapback=False)
    assert cmd[0] == str(vp) and cmd[1] == "-u" and cmd[2].endswith("engine_ideogram.py")
    assert "--prompt" in cmd and cmd[cmd.index("--prompt") + 1] == "make it blue"
    assert cmd[cmd.index("--weights-dir") + 1] == str(app / "nf4")
    assert cmd[cmd.index("--variant") + 1] == "nf4"
    assert cmd[cmd.index("--steps") + 1] == "8" and cmd[cmd.index("--seed") + 1] == "7"
    assert "--no-snapback" in cmd
    cmd2 = ig.build_ideogram_command(tmp_path / "in.png", tmp_path / "out.png", "x")
    assert "--no-snapback" not in cmd2 and cmd2[cmd2.index("--steps") + 1] == "12"

    with pytest.raises(ValueError, match="prompt"):
        ig.validate_ideogram_settings("  ", "fp8", 12)
    with pytest.raises(ValueError, match="variant"):
        ig.validate_ideogram_settings("p", "bf16", 12)
    with pytest.raises(ValueError, match="steps"):
        ig.validate_ideogram_settings("p", "fp8", 0)
    ig.validate_ideogram_settings("make it blue", "fp8", 12)


def test_ideogram_edit_validates_before_spawning(tmp_path, monkeypatch):
    monkeypatch.setattr(ig, "ideogram_installed", lambda _v="fp8": False)
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="prompt"):
        ig.ideogram_edit(frame, "")
    with pytest.raises(RuntimeError, match="setup_engines.py ideogram"):
        ig.ideogram_edit(frame, "make it blue")
    monkeypatch.setattr(ig, "ideogram_installed", lambda _v="fp8": True)
    with pytest.raises(ValueError, match="256"):
        ig.ideogram_edit(np.zeros((64, 48, 3), dtype=np.uint8), "make it blue")


class _FakeProc:
    """Minimal Popen stand-in: stdout lines already available, exits 0."""

    def __init__(self, lines: list[str]):
        self.stdout = io.StringIO("\n".join(lines) + "\n")
        self.pid = 4242
        self.returncode = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


def test_ideogram_edit_roundtrip_with_fake_helper(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(ig, "ideogram_installed", lambda _v="fp8": True)
    monkeypatch.setattr(ig, "engine_python", lambda _e: tmp_path / "py.exe")
    monkeypatch.setattr(ig, "engine_app_dir", lambda _e: tmp_path)
    seen: dict = {}

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        out = cmd[cmd.index("--out") + 1]
        # the model snaps to a 32 px grid and returns a different size -> the runner resizes back
        Image.fromarray(np.full((512, 640, 3), 128, dtype=np.uint8)).save(out)
        return _FakeProc(["PROGRESS 0.0500 loading Ideogram 4.6", "PROGRESS 0.3500 generating (7 steps)",
                          "PROGRESS 1.0000 done"])

    monkeypatch.setattr(ig, "popen_hidden", fake_popen)
    frame = np.full((300, 400, 3), 20, dtype=np.uint8)
    out = ig.ideogram_edit(frame, "make it grey", steps=7, seed=3)
    assert out.shape == (300, 400, 3) and out.dtype == np.uint8
    assert int(out.min()) == 128 and int(out.max()) == 128  # the fake helper's image, resized
    assert seen["cmd"][seen["cmd"].index("--steps") + 1] == "7"
    assert "--no-snapback" not in seen["cmd"]

    # a failing helper raises RuntimeError with its tail
    def failing_popen(cmd, **kwargs):
        return _FakeProc(["loading...", "ERROR boom"])

    monkeypatch.setattr(ig, "popen_hidden", failing_popen)
    with pytest.raises(RuntimeError, match="Ideogram edit failed"):
        ig.ideogram_edit(frame, "make it grey")


def test_ideogram_edit_cancel_kills_the_helper(tmp_path, monkeypatch):
    import threading
    import time

    from aive.core.jobqueue import ControlToken, PipelineCancelled

    monkeypatch.setattr(ig, "ideogram_installed", lambda _v="fp8": True)
    monkeypatch.setattr(ig, "engine_app_dir", lambda _e: tmp_path)
    monkeypatch.setattr(
        ig, "build_ideogram_command",
        lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    tok = ControlToken()
    threading.Timer(0.5, tok.request_cancel).start()
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    t0 = time.time()
    with pytest.raises(PipelineCancelled):
        ig.ideogram_edit(frame, "make it blue", control=tok)
    assert time.time() - t0 < 15  # killed promptly, not after 60 s


# -- image pipeline ----------------------------------------------------------------


def test_image_pipeline_runs_ideogram_first(tmp_path, monkeypatch):
    from PIL import Image

    from aive.core.orchestrator import run_pipeline

    png = tmp_path / "img.png"
    Image.fromarray(np.full((300, 400, 3), 90, dtype=np.uint8)).save(png)
    calls: list[dict] = []

    def fake_edit(frame, prompt, **kwargs):
        calls.append({"prompt": prompt, **kwargs, "shape": frame.shape})
        out = frame.copy()
        out[:] = 7
        return out

    monkeypatch.setattr(ig, "ideogram_edit", fake_edit)
    cfg = PipelineConfig(sr_enabled=False, widescreen_enabled=False, qa_enabled=False, face_enabled=False,
                         image_output_format="png", ideogram_enabled=True, ideogram_prompt="make it dark",
                         ideogram_variant="nf4", ideogram_steps=9, ideogram_seed=11, ideogram_snapback=False)
    out = tmp_path / "img_out.png"
    res = run_pipeline("ide1", png, out, cfg)
    assert res["output_path"] == str(out)
    assert len(calls) == 1
    c = calls[0]
    assert c["prompt"] == "make it dark" and c["variant"] == "nf4"
    assert c["steps"] == 9 and c["seed"] == 11 and c["snapback"] is False
    assert c["shape"] == (300, 400, 3)
    from aive.stages.encode import decode_image

    assert int(decode_image(out).max()) == 7  # the edited frame is what gets encoded

    # disabled (default): the helper is never called
    calls.clear()
    cfg2 = dataclasses.replace(cfg, ideogram_enabled=False)
    run_pipeline("ide2", png, tmp_path / "img_out2.png", cfg2)
    assert calls == []


# -- UI ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_settings_page_ideogram_group_gating_and_roundtrip(qapp):
    from aive.ui.pages.settings_page import GROUP_IDEOGRAM, IMAGE_GROUPS, SettingsPage

    assert GROUP_IDEOGRAM in IMAGE_GROUPS
    sp = SettingsPage(scroll=False)
    assert GROUP_IDEOGRAM in sp.group_titles()
    assert sp.minimumSizeHint().width() < 1000

    sp.load(Settings(ideogram_enabled=False))
    assert sp.ideogram_cb.isChecked() is False
    for w in (sp.ideogram_prompt_edit, sp.ideogram_prompt_lbl, sp.ideogram_variant_combo,
              sp.ideogram_steps_spin, sp.ideogram_seed_spin, sp.ideogram_snapback_cb):
        assert w.isEnabled() is False
    sp.ideogram_cb.setChecked(True)
    assert sp.ideogram_prompt_edit.isEnabled() and sp.ideogram_variant_combo.isEnabled()
    assert sp.ideogram_steps_spin.isEnabled() and sp.ideogram_snapback_cb.isEnabled()

    sp.load(Settings(ideogram_enabled=True, ideogram_prompt="add a hat", ideogram_variant="nf4",
                     ideogram_steps=8, ideogram_seed=5, ideogram_snapback=False))
    assert sp.ideogram_prompt_edit.text() == "add a hat"
    assert sp.ideogram_variant_combo.currentData() == "nf4"
    assert sp.ideogram_steps_spin.value() == 8 and sp.ideogram_seed_spin.value() == 5
    assert sp.ideogram_snapback_cb.isChecked() is False
    d = sp.collect()
    assert d["ideogram_enabled"] is True and d["ideogram_prompt"] == "add a hat"
    assert d["ideogram_variant"] == "nf4" and d["ideogram_steps"] == 8
    assert d["ideogram_seed"] == 5 and d["ideogram_snapback"] is False
    assert set(k for k in d if k.startswith("ideogram_")) <= {f.name for f in dataclasses.fields(Settings)}
    sp.deleteLater()


def test_home_image_tab_shows_the_ideogram_group(qapp):
    from aive.ui.pages.home_page import HomePage
    from aive.ui.pages.settings_page import GROUP_IDEOGRAM

    home = HomePage()
    home.show_tab("image")
    assert GROUP_IDEOGRAM in [t for t, b in home.image_options._groups.items() if b.isVisibleTo(home.image_options)]
    home.deleteLater()


def test_preview_page_image_before_after(qapp, tmp_path):
    from PIL import Image

    from aive.ui.pages.preview_page import PreviewPage

    src = tmp_path / "before.png"
    out = tmp_path / "after.png"
    Image.fromarray(np.full((48, 64, 3), 40, dtype=np.uint8)).save(src)
    Image.fromarray(np.full((192, 256, 3), 200, dtype=np.uint8)).save(out)
    page = PreviewPage()
    page.show()
    page.set_image_job(str(src), str(out))
    assert page.compare._before is not None and page.compare._after is not None
    assert page.compare._before.width() == 64 and page.compare._after.width() == 256
    assert page.image_label.isVisibleTo(page)
    text = page.image_label.text()
    assert "Before: before.png (64×48)" in text and "After: after.png (256×192)" in text
    assert page.slider.isEnabled() is False
    assert page._slider_row.isVisibleTo(page) is False and page.strip.isVisibleTo(page) is False

    # back to video mode: the slider row / timeline come back, the image header hides
    page.set_job(None, None)
    assert page.image_label.isVisibleTo(page) is False
    assert page._slider_row.isVisibleTo(page) is True and page.strip.isVisibleTo(page) is True
    assert page.compare._before is None
    page.deleteLater()


def test_main_window_image_job_shows_preview(qapp, tmp_path):
    from PySide6.QtWidgets import QApplication  # noqa: F401

    from aive.ui.main_window import MainWindow

    win = MainWindow(settings_path=str(tmp_path / "settings.json"))
    try:
        src = tmp_path / "before.png"
        out = tmp_path / "after.png"
        from PIL import Image

        Image.fromarray(np.full((48, 64, 3), 40, dtype=np.uint8)).save(src)
        Image.fromarray(np.full((48, 64, 3), 200, dtype=np.uint8)).save(out)
        win.queue.append({"path": str(src), "kind": "image", "info": None, "info_text": "", "status": "processing",
                          "detail": ""})
        win._current = win.queue[-1]
        win._on_worker_event({"type": "job_finished", "ok": True, "output_path": str(out), "elapsed_s": 2.0,
                              "report": None, "report_files": None})
        assert win.preview_page.compare._before is not None
        assert win.preview_page.compare._after is not None
        assert "Before: before.png" in win.preview_page.image_label.text()
        assert win.nav.currentRow() == 4  # Preview page
    finally:
        win.close()
