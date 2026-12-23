"""LTX-2.5 video upscale (WanGP, model ltx25_x2): the Refine Details IC-LoRA is the default
(the Pixel Spatial Upscaler is the opt-in creative mode); settings -> config -> UpscaleConfig,
the runner command, the helper CLI defaults/prompt and the UI group (no GPU)."""
from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path

import numpy as np
import pytest


def _load_helper():
    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_ltx.py"
    spec = importlib.util.spec_from_file_location("engine_ltx_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- settings / config ------------------------------------------------------------


def test_defaults_and_settings_to_upscale_config():
    from aive.config import DEFAULTS, Settings
    from aive.core.orchestrator import PipelineConfig

    assert DEFAULTS["ltx_upscale_mode"] == "refine"
    assert DEFAULTS["ltx_refine_prompt"] == "" and DEFAULTS["ltx_refine_gentle"] is True
    assert DEFAULTS["ltx_refine_window"] == 97 and DEFAULTS["ltx_refine_tiles"] == 0

    s = Settings(sr_enabled=True, sr_model="ltx25_x2", sr_scale=2, ltx_upscale_mode="pixel",
                 ltx_refine_prompt="crisp fine grain", ltx_refine_gentle=False,
                 ltx_refine_window=65, ltx_refine_tiles=4)
    pc = PipelineConfig.from_settings(s)
    assert pc.ltx_upscale_mode == "pixel" and pc.ltx_refine_prompt == "crisp fine grain"
    assert pc.ltx_refine_gentle is False and pc.ltx_refine_window == 65 and pc.ltx_refine_tiles == 4
    uc = pc.upscale_config()
    assert uc.ltx_upscale_mode == "pixel" and uc.ltx_refine_prompt == "crisp fine grain"
    assert uc.ltx_refine_gentle is False and uc.ltx_refine_window == 65 and uc.ltx_refine_tiles == 4

    # they change pixels -> part of the job fingerprint (chunks invalidate)
    base = PipelineConfig.from_settings(Settings())
    for field, value in (("ltx_upscale_mode", "pixel"), ("ltx_refine_prompt", "soft"),
                         ("ltx_refine_gentle", False), ("ltx_refine_window", 49), ("ltx_refine_tiles", 2)):
        other = PipelineConfig.from_settings(Settings(**{field: value}))
        assert other.content_fingerprint() != base.content_fingerprint(), field


def test_ltx_enabled_checkbox_is_an_upscale_pass():
    """'Enable LTX-2.5 Refine Details pass' = the ltx25_x2 pass (alone or appended), never duplicated."""
    from aive.config import DEFAULTS, Settings
    from aive.core.orchestrator import PipelineConfig

    assert DEFAULTS["ltx_enabled"] is False and DEFAULTS["ltx_scale"] == 2
    # nothing enabled -> no upscale config at all
    assert PipelineConfig.from_settings(Settings()).upscale_config() is None

    # LTX alone: one pass, the model defaults to refine details, scale from ltx_scale
    pc = PipelineConfig.from_settings(Settings(ltx_enabled=True))
    assert pc.ltx_enabled is True
    uc = pc.upscale_config()
    assert uc is not None and [(p.model, p.scale) for p in uc.passes] == [("ltx25_x2", 2)]
    pc1 = PipelineConfig.from_settings(Settings(ltx_enabled=True, ltx_scale=1))
    assert [(p.model, p.scale) for p in pc1.upscale_config().passes] == [("ltx25_x2", 1)]

    # SR + LTX: SR pass first, LTX appended; then SDXL last
    pc2 = PipelineConfig.from_settings(Settings(sr_enabled=True, sr_model="realesrgan_x2", sr_scale=2,
                                                ltx_enabled=True, sdxl_hires_enabled=True))
    assert [(p.model, p.scale) for p in pc2.upscale_config().passes] == [
        ("realesrgan_x2", 2), ("ltx25_x2", 2), ("sdxl_hires_x2", 1)]

    # ltx25_x2 already picked as Pass 1 + checkbox on -> single LTX pass (no duplicate)
    pc3 = PipelineConfig.from_settings(Settings(sr_enabled=True, sr_model="ltx25_x2", sr_scale=2, ltx_enabled=True))
    assert [(p.model, p.scale) for p in pc3.upscale_config().passes] == [("ltx25_x2", 2)]


# -- helper CLI ---------------------------------------------------------------------


def test_helper_defaults_are_refine_details():
    h = _load_helper()
    a = h.build_parser().parse_args(["--wangp", "W", "--in", "a.mkv", "--out", "b.mp4"])
    assert a.method == "ltx25_refine"
    assert a.gentle is True and a.refine_window == 97 and a.refine_tiles == 0
    assert a.prompt == "" and a.scale == "2"
    a2 = h.build_parser().parse_args(["--wangp", "W", "--in", "a.mkv", "--out", "b.mp4",
                                      "--no-gentle", "--refine-window", "49", "--refine-tiles", "3",
                                      "--method", "ltx25"])
    assert a2.gentle is False and a2.refine_window == 49 and a2.refine_tiles == 3 and a2.method == "ltx25"
    # the refiner style prompt: empty -> WanGP's own default; the pixel upscaler gets a generic prompt
    assert h.style_prompt_for("ltx25_refine", "  ") == ""
    assert h.style_prompt_for("ltx25_refine", " crisp fine grain ") == "crisp fine grain"
    assert h.style_prompt_for("ltx25", "") == h.PIXEL_DEFAULT_PROMPT
    assert h.style_prompt_for("ltx25", "film look") == "film look"


# -- EngineFileRunner command ---------------------------------------------------------


class _FakeProc:
    def __init__(self, out: Path, lines=("PROGRESS 0.5 refining", "PROGRESS 1 done")):
        self.stdout = io.StringIO("\n".join(lines) + "\n")
        out.write_bytes(b"fake-video")
        self.rc = 0

    def wait(self, timeout=None):
        return self.rc


def _run_runner(monkeypatch, tmp_path, **kw):
    from aive.stages.upscale import engine_runner as er

    seen: dict = {}
    monkeypatch.setattr(er, "engine_installed", lambda name: True)
    monkeypatch.setattr(er, "engine_python", lambda engine: tmp_path / "venv_ltx" / "python.exe")
    monkeypatch.setattr(er, "engine_app_dir", lambda engine: tmp_path / "wangp")
    monkeypatch.setattr(er, "_helper", lambda name: tmp_path / "helpers" / name)
    monkeypatch.setattr(er, "encode_lossless", lambda *a, **k: None)

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        return _FakeProc(Path(cmd[cmd.index("--out") + 1]))

    monkeypatch.setattr(er, "popen_hidden", fake_popen)
    w, h = 64, 48
    frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(4)]
    monkeypatch.setattr(er, "decode_frames", lambda p: [np.zeros((h * 2, w * 2, 3), dtype=np.uint8) for _ in range(4)])
    runner = er.EngineFileRunner("ltx25_x2", scale=2, **kw)
    out = runner.run(iter(frames), w, h, tmp_path / "work", expected=4)
    assert len(out) == 4 and out[0].shape == (h * 2, w * 2, 3)
    return seen["cmd"]


def test_runner_default_is_refine_details(monkeypatch, tmp_path):
    cmd = _run_runner(monkeypatch, tmp_path)
    val = lambda flag: cmd[cmd.index(flag) + 1]  # noqa: E731
    assert val("--method") == "ltx25_refine" and val("--scale") == "2"
    assert "--gentle" in cmd and "--no-gentle" not in cmd
    assert val("--refine-window") == "97" and val("--refine-tiles") == "0"
    assert val("--prompt") == ""
    # the refine-details LoRA is the one WanGP loaded for this method (not the pixel upscaler)
    assert val("--method") != "ltx25"


def test_runner_passes_refine_options(monkeypatch, tmp_path):
    cmd = _run_runner(monkeypatch, tmp_path, prompt="crisp fine grain, sharp edges", gentle=False,
                      refine_window=65, refine_tiles=2)
    val = lambda flag: cmd[cmd.index(flag) + 1]  # noqa: E731
    assert val("--method") == "ltx25_refine" and "--no-gentle" in cmd and "--gentle" not in cmd
    assert val("--refine-window") == "65" and val("--refine-tiles") == "2"
    assert val("--prompt") == "crisp fine grain, sharp edges"


def test_runner_pixel_mode_is_creative_opt_in(monkeypatch, tmp_path):
    cmd = _run_runner(monkeypatch, tmp_path, mode="pixel", prompt="film look")
    val = lambda flag: cmd[cmd.index(flag) + 1]  # noqa: E731
    assert val("--method") == "ltx25" and val("--prompt") == "film look"
    assert "--gentle" not in cmd and "--no-gentle" not in cmd
    assert "--refine-window" not in cmd and "--refine-tiles" not in cmd


def test_stage_passes_ltx_config_to_the_runner(monkeypatch):
    from aive.stages.upscale import stage as st

    captured: dict = {}

    class FakeRunner:
        def __init__(self, model_name, **kw):
            captured["model"] = model_name
            captured.update(kw)
            raise SystemExit("stop after construction")

    from aive.stages.upscale import engine_runner as er

    monkeypatch.setattr(er, "EngineFileRunner", FakeRunner)
    cfg = st.UpscaleConfig(enabled=True, model="ltx25_x2", scale=2, ltx_upscale_mode="refine",
                           ltx_refine_prompt="sharp grain", ltx_refine_gentle=False,
                           ltx_refine_window=81, ltx_refine_tiles=3)
    stage = st.UpscaleStage(cfg)
    from aive.core.orchestrator import StageContext

    try:
        list(stage.process(iter([np.zeros((48, 64, 3), dtype=np.uint8)] * 2),
                           StageContext(width=64, height=48, fps="24")))
    except BaseException as exc:  # the fake runner stops the pass after recording its arguments
        assert "stop after construction" in str(exc)
    assert captured["model"] == "ltx25_x2"
    assert captured["mode"] == "refine" and captured["prompt"] == "sharp grain"
    assert captured["gentle"] is False and captured["refine_window"] == 81 and captured["refine_tiles"] == 3
    assert captured["scale"] == 2


# -- UI -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_settings_page_ltx_group_gating_and_round_trip(qapp):
    from aive.config import Settings
    from aive.ui.pages.settings_page import GROUP_LTX, IMAGE_GROUPS, SettingsPage

    assert GROUP_LTX not in IMAGE_GROUPS  # video-only group
    sp = SettingsPage(scroll=False)
    assert GROUP_LTX in sp.group_titles()

    # default: not enabled anywhere -> the LTX options are greyed out (nothing runs)
    sp.load(Settings())
    assert sp.ltx_cb.isChecked() is False
    assert not sp.ltx_mode_combo.isEnabled() and not sp.ltx_prompt_edit.isEnabled()
    assert not sp.ltx_gentle_cb.isEnabled() and not sp.ltx_scale_combo.isEnabled()

    # ticking the LTX checkbox activates the group
    sp.ltx_cb.setChecked(True)
    assert sp.ltx_mode_combo.isEnabled() and sp.ltx_prompt_edit.isEnabled()
    assert sp.ltx_scale_combo.isEnabled()
    assert sp.ltx_gentle_cb.isEnabled() and sp.ltx_window_spin.isEnabled() and sp.ltx_tiles_spin.isEnabled()
    assert sp.ltx_mode_combo.currentData() == "refine"
    assert sp.ltx_gentle_cb.isChecked() and sp.ltx_window_spin.value() == 97 and sp.ltx_tiles_spin.value() == 0

    sp.ltx_mode_combo.setCurrentIndex(sp.ltx_mode_combo.findData("pixel"))
    assert not sp.ltx_gentle_cb.isEnabled() and not sp.ltx_window_spin.isEnabled()
    assert not sp.ltx_tiles_spin.isEnabled() and sp.ltx_prompt_edit.isEnabled()
    sp.ltx_mode_combo.setCurrentIndex(sp.ltx_mode_combo.findData("refine"))
    assert sp.ltx_gentle_cb.isEnabled()

    # unticking it greys the group again; picking ltx25_x2 as Pass 1 model activates it instead
    sp.ltx_cb.setChecked(False)
    assert not sp.ltx_mode_combo.isEnabled()
    sp.sr_cb.setChecked(True)
    sp.sr_combo.setCurrentIndex(sp.sr_combo.findData("ltx25_x2"))
    assert sp.ltx_mode_combo.isEnabled() and sp.ltx_prompt_edit.isEnabled() and sp.ltx_gentle_cb.isEnabled()
    assert sp.collect()["ltx_enabled"] is False  # the checkbox stays off; the resolved pass comes from sr_passes
    sp.sr_cb.setChecked(False)
    assert not sp.ltx_mode_combo.isEnabled()

    sp.load(Settings(ltx_enabled=True, ltx_scale=1, ltx_upscale_mode="pixel", ltx_refine_prompt="crisp fine grain",
                     ltx_refine_gentle=False, ltx_refine_window=65, ltx_refine_tiles=4))
    assert sp.ltx_cb.isChecked() is True and sp.ltx_scale_combo.currentData() == 1
    assert sp.ltx_mode_combo.isEnabled() and sp.ltx_mode_combo.currentData() == "pixel"
    assert sp.ltx_prompt_edit.text() == "crisp fine grain"
    assert sp.ltx_gentle_cb.isChecked() is False
    assert sp.ltx_window_spin.value() == 65 and sp.ltx_tiles_spin.value() == 4
    d = sp.collect()
    assert d["ltx_enabled"] is True and d["ltx_scale"] == 1
    assert d["ltx_upscale_mode"] == "pixel" and d["ltx_refine_prompt"] == "crisp fine grain"
    assert d["ltx_refine_gentle"] is False and d["ltx_refine_window"] == 65 and d["ltx_refine_tiles"] == 4
    sp.deleteLater()
