"""TaoMate-RefVSR (MiniMax-H3 Ref2VA reference-guided 2x/3x/4x restoration): registry wiring,
command building and settings plumbing — without the 144 GB weights."""
from __future__ import annotations

from pathlib import Path

import pytest

from aive.models.registry import get_model
from aive.stages.upscale import engine_runner as er


def _fake_taomate_env(tmp_path: Path, monkeypatch):
    """Point the runner at a fake taomate install (venv python + app dir + weights)."""
    app = tmp_path / "taomate"
    weights = app / "weights"
    (weights / "MiniMax-H3" / "Ref2VA").mkdir(parents=True)
    (weights / "TaoMate-RefVSR").mkdir(parents=True)
    (tmp_path / "venv_taomate" / "Scripts").mkdir(parents=True)
    monkeypatch.setattr(er, "engine_installed", lambda name: True)
    monkeypatch.setattr(er, "engine_python", lambda engine: tmp_path / f"venv_{er.engine_venv(engine)}" / "Scripts" / "python.exe")
    monkeypatch.setattr(er, "engine_app_dir", lambda engine: app if engine == "taomate" else tmp_path / engine)
    monkeypatch.setattr(er, "_helper", lambda name: tmp_path / name)
    return app, weights


def test_taomate_models_registered():
    for name, scale in (("taomate_x2", 2), ("taomate_x3", 3), ("taomate_x4", 4)):
        spec = er.ENGINE_SPECS[name]
        assert spec.engine == "taomate" and spec.scale == scale and spec.kind == "file"
        info = get_model(name, task="sr")
        assert info.kind == "engine_file"
        assert "MiniMax H3 Community License" in info.license
    assert er.engine_venv("taomate") == "taomate"
    assert "setup_engines.py taomate" in er.engine_hint("taomate_x2")


def test_taomate_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert er.engine_installed("taomate_x2") is False
    with pytest.raises(RuntimeError, match="setup_engines.py taomate"):
        er.EngineFileRunner("taomate_x2", scale=2, prompt="x")


def test_taomate_command_uses_low_vram_and_references(tmp_path, monkeypatch):
    app, weights = _fake_taomate_env(tmp_path, monkeypatch)
    ref1 = tmp_path / "ref_front.png"
    ref2 = tmp_path / "ref_side.png"
    hd = tmp_path / "opening.png"
    for p in (ref1, ref2, hd):
        p.write_bytes(b"x")
    work = tmp_path / "work"
    work.mkdir()
    runner = er.EngineFileRunner("taomate_x3", scale=3, prompt="  A tea tin with <Picture 1> lettering.  ",
                                 refs=(str(ref1), str(ref2)), hd_ref=str(hd), steps=1, sigma=0.7, seed=7)
    cmd = runner._build_command(work / "input.mkv", work / "output.mp4", work)

    assert cmd[1:4] == ["-u", "-m", "h3vsr.cli"]
    def val(flag):
        return cmd[cmd.index(flag) + 1]
    assert val("--model-root") == str(weights / "MiniMax-H3")
    assert val("--weights") == str(weights / "TaoMate-RefVSR")
    assert val("--scale") == "3" and val("--steps") == "1" and val("--sigma") == "0.7" and val("--seed") == "7"
    assert "--low-vram" in cmd and val("--tp") == "1" and val("--ulysses") == "1"
    assert val("--work-dir") == str(work)
    assert val("--prompt-file") == str(work / "prompt.txt")
    assert (work / "prompt.txt").read_text(encoding="utf-8") == "A tea tin with <Picture 1> lettering."
    refs = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--ref"]
    assert refs == [str(ref1), str(ref2)]
    assert val("--hd-reference") == str(hd)


def test_taomate_requires_prompt_and_existing_references(tmp_path, monkeypatch):
    _fake_taomate_env(tmp_path, monkeypatch)
    work = tmp_path / "w"
    work.mkdir()
    runner = er.EngineFileRunner("taomate_x2", scale=2, prompt="   ")
    with pytest.raises(RuntimeError, match="restoration prompt"):
        runner._build_command(work / "in.mkv", work / "out.mp4", work)
    runner = er.EngineFileRunner("taomate_x2", scale=2, prompt="p", refs=(str(tmp_path / "missing.png"),))
    with pytest.raises(RuntimeError, match="reference image not found"):
        runner._build_command(work / "in.mkv", work / "out.mp4", work)


def test_ltx_command_unchanged(tmp_path, monkeypatch):
    _fake_taomate_env(tmp_path, monkeypatch)
    work = tmp_path / "w"
    work.mkdir()
    runner = er.EngineFileRunner("ltx25_x2", scale=2, prompt="refine")
    cmd = runner._build_command(work / "in.mkv", work / "out.mp4", work)
    assert str(cmd[2]).endswith("engine_ltx.py") and "--wangp" in cmd and "--method" in cmd
    assert cmd[cmd.index("--method") + 1] == "ltx25" and cmd[cmd.index("--prompt") + 1] == "refine"


def test_taomate_settings_flow_to_upscale_config(tmp_path):
    from aive.config import DEFAULTS, Settings
    from aive.core.orchestrator import PipelineConfig

    assert DEFAULTS["taomate_prompt"] == "" and DEFAULTS["taomate_steps"] == 2
    s = Settings(
        sr_enabled=True, sr_model="taomate_x3", sr_scale=3,
        taomate_prompt="A watch with engraved lettering", taomate_refs=[str(tmp_path / "a.png")],
        taomate_hd_ref=str(tmp_path / "hd.png"), taomate_steps=1, taomate_sigma=0.6, taomate_seed=11,
    )
    pc = PipelineConfig.from_settings(s)
    assert pc.taomate_prompt == "A watch with engraved lettering"
    assert pc.taomate_refs == (str(tmp_path / "a.png"),)
    assert pc.taomate_hd_ref == str(tmp_path / "hd.png")
    assert (pc.taomate_steps, pc.taomate_sigma, pc.taomate_seed) == (1, 0.6, 11)
    uc = pc.upscale_config()
    assert uc.taomate_prompt == pc.taomate_prompt and uc.taomate_refs == [str(tmp_path / "a.png")]
    assert uc.taomate_steps == 1 and uc.taomate_sigma == 0.6 and uc.taomate_seed == 11
    # content fingerprint changes when the prompt changes
    pc2 = PipelineConfig.from_settings(Settings(sr_enabled=True, sr_model="taomate_x3", sr_scale=3,
                                                 taomate_prompt="different prompt"))
    assert pc.content_fingerprint() != pc2.content_fingerprint()


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_taomate_settings_round_trip(qapp):
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    page.taomate_prompt_edit.setPlainText("  A bottle label <Picture 1>  ")
    page.taomate_refs_edit.setText("C:/refs/a.png; C:/refs/b.png;")
    page.taomate_hd_edit.setText("C:/refs/opening.png")
    page.taomate_steps_combo.setCurrentIndex(1)  # 1 step
    page.taomate_sigma_spin.setValue(0.65)
    page.taomate_seed_spin.setValue(123)
    data = page.collect()
    assert data["taomate_prompt"] == "A bottle label <Picture 1>"
    assert data["taomate_refs"] == ["C:/refs/a.png", "C:/refs/b.png"]
    assert data["taomate_hd_ref"] == "C:/refs/opening.png"
    assert data["taomate_steps"] == 1 and abs(data["taomate_sigma"] - 0.65) < 1e-9 and data["taomate_seed"] == 123
    page.deleteLater()
