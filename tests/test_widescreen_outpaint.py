"""Generative widescreen outpainting (LTX-2.5 22B + In-Outpainting IC-LoRA through WanGP):
config flow, runner command, stage wiring and the helper's frame-window maths (no GPU)."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aive.core.orchestrator import PipelineConfig, StageContext
from aive.stages.widescreen import outpaint as op
from aive.stages.widescreen.stage import WidescreenConfig, WidescreenStage


def _load_helper():
    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_outpaint.py"
    spec = importlib.util.spec_from_file_location("engine_outpaint_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frame_window_maths():
    h = _load_helper()
    # LTX frame counts are 8k+1, minimum 17
    assert h.valid_frames(17) == 17
    assert h.valid_frames(18) == 25
    assert h.valid_frames(20) == 25
    assert h.valid_frames(25) == 25
    assert h.valid_frames(10) == 17
    assert h.valid_frames(49) == 49
    for n in (1, 8, 16, 17, 24, 33, 40, 64, 97, 121):
        v = h.valid_frames(n)
        assert (v - 1) % 8 == 0 and v >= max(17, n)
        if n >= 17:
            assert v - n < 8
    assert h.DEFAULT_PROMPT.strip() and h.MODEL_TYPE == "ltx2_25_22B_distilled"


def test_resolution_and_ratio_helpers():
    assert op.default_resolution(16 / 9) == "1280x704"
    assert op.default_resolution(21 / 9) == "1536x640"
    assert op.default_resolution(4 / 3) == "1280x960"
    assert op.default_resolution(1.0) == "1024x1024"
    assert op.default_resolution(9 / 16) == "704x1280"
    assert op.ratio_string(16 / 9) == "1.7778:1"
    for res in op.RESOLUTIONS.values():
        w, hh = (int(v) for v in res.split("x"))
        assert w % 64 == 0 and hh % 64 == 0
        assert 0.8e6 <= w * hh <= 1.35e6


def test_outpaint_not_installed_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert op.outpaint_installed() is False
    assert "setup_engines.py ltx" in op.outpaint_hint()
    with pytest.raises(RuntimeError, match="setup_engines.py ltx"):
        op.OutpaintRunner(ratio="1.7778:1")


def test_outpaint_runner_command(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "outpaint_installed", lambda: True)
    monkeypatch.setattr(op, "engine_python", lambda engine: tmp_path / "venv_ltx" / "Scripts" / "python.exe")
    monkeypatch.setattr(op, "engine_app_dir", lambda engine: tmp_path / "wangp")
    monkeypatch.setattr(op, "_helper", lambda name: tmp_path / "helpers" / name)
    runner = op.OutpaintRunner(ratio="1.7778:1", resolution="1536x640", prompt="sunlit room", seed=7, window_frames=49)
    work = tmp_path / "w"
    work.mkdir()
    cmd = runner._build_command(work / "input.mkv", work / "outpaint.mp4", work)

    assert cmd[1:3] == ["-u", str(tmp_path / "helpers" / "engine_outpaint.py")]
    def val(flag):
        return cmd[cmd.index(flag) + 1]
    assert val("--wangp") == str(tmp_path / "wangp")
    assert val("--ratio") == "1.7778:1" and val("--resolution") == "1536x640"
    assert val("--prompt") == "sunlit room" and val("--profile") == "1" and val("--seed") == "7"
    assert val("--window-frames") == "49" and val("--attention") == "sdpa"
    assert val("--in").endswith("input.mkv") and val("--out").endswith("outpaint.mp4")
    # default resolution when none given
    assert op.OutpaintRunner(ratio="1.7778:1").resolution == "1280x704"


def test_ltx_outpaint_stage_uses_runner(monkeypatch):
    calls = {}

    class FakeRunner:
        def __init__(self, **kw):
            calls["init"] = kw

        def run(self, frames, width, height, target_w, target_h, work_dir, expected=None, ctl=None):
            calls["run"] = dict(width=width, height=height, target_w=target_w, target_h=target_h, expected=expected)
            frames = list(frames)
            assert len(frames) == expected
            return [np.zeros((target_h, target_w, 3), dtype=np.uint8) for _ in range(expected)]

    monkeypatch.setattr(op, "OutpaintRunner", FakeRunner)
    src = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(12)]
    cfg = WidescreenConfig(enabled=True, target_aspect="16:9", mode="ltx_outpaint",
                           outpaint_resolution="auto", outpaint_prompt="beach", outpaint_seed=9)
    stage = WidescreenStage(cfg)
    ctx = StageContext(width=320, height=240, fps="24")
    out = list(stage.process(iter(src), ctx))
    assert len(out) == 12
    tw, th = stage.output_dims(ctx)
    assert all(f.shape == (th, tw, 3) for f in out)
    assert calls["init"] == {"ratio": "1.7778:1", "resolution": "1280x704", "prompt": "beach", "seed": 9,
                             "window_frames": 49}
    assert calls["run"] == dict(width=320, height=240, target_w=tw, target_h=th, expected=12)


def test_ltx_outpaint_stage_raises_without_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    stage = WidescreenStage(WidescreenConfig(enabled=True, target_aspect="16:9", mode="ltx_outpaint"))
    ctx = StageContext(width=320, height=240, fps="24")
    with pytest.raises(RuntimeError, match="setup_engines.py ltx"):
        list(stage.process(iter([np.zeros((240, 320, 3), dtype=np.uint8)] * 3), ctx))


def test_widescreen_outpaint_settings_flow():
    from aive.config import DEFAULTS, Settings

    assert DEFAULTS["widescreen_outpaint_resolution"] == "auto"
    assert DEFAULTS["widescreen_outpaint_prompt"] == "" and DEFAULTS["widescreen_outpaint_seed"] == 42
    s = Settings(widescreen_enabled=True, widescreen_mode="ltx_outpaint", widescreen_target_aspect="21:9",
                 widescreen_outpaint_resolution="1536x640", widescreen_outpaint_prompt="extend the wall", widescreen_outpaint_seed=5)
    pc = PipelineConfig.from_settings(s)
    wc = pc.widescreen_config()
    assert wc.mode == "ltx_outpaint" and wc.target_aspect == "21:9"
    assert wc.outpaint_resolution == "1536x640" and wc.outpaint_prompt == "extend the wall" and wc.outpaint_seed == 5
    assert wc.outpaint_window_frames == 49
    # the outpaint prompt is part of the job fingerprint
    pc2 = PipelineConfig.from_settings(Settings(widescreen_enabled=True, widescreen_mode="ltx_outpaint",
                                                widescreen_outpaint_prompt="other"))
    assert pc.content_fingerprint() != pc2.content_fingerprint()


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_widescreen_outpaint_round_trip(qapp):
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    modes = [page.ws_mode_combo.itemData(i) for i in range(page.ws_mode_combo.count())]
    assert "ltx_outpaint" in modes and "generative_outpaint" in modes  # mirror stays available
    page.ws_mode_combo.setCurrentIndex(modes.index("ltx_outpaint"))
    page.ws_outpaint_prompt_edit.setText("  a bright hallway  ")
    res = [page.ws_outpaint_res_combo.itemData(i) for i in range(page.ws_outpaint_res_combo.count())]
    assert res[0] == "auto" and "1280x704" in res
    page.ws_outpaint_res_combo.setCurrentIndex(res.index("1280x960"))
    page.ws_outpaint_seed_spin.setValue(1234)
    data = page.collect()
    assert data["widescreen_mode"] == "ltx_outpaint"
    assert data["widescreen_outpaint_prompt"] == "a bright hallway"
    assert data["widescreen_outpaint_resolution"] == "1280x960"
    assert data["widescreen_outpaint_seed"] == 1234
    page.deleteLater()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not on PATH")
def test_helper_cut_pad_trim_and_concat(tmp_path):
    h = _load_helper()
    src = tmp_path / "src.mp4"
    r = subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=160x120:rate=24:duration=1.3", "-frames:v", "30",
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(src),
    ], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = h.probe_video(src)
    assert info == {"width": 160, "height": 120, "frames": 30, "fps": 24.0}

    # a 20-frame window is padded to 25 (8k+1) for the model
    part = tmp_path / "part.mp4"
    h.cut_window(src, part, 0, 20, 25, 24.0)
    assert h.probe_video(part)["frames"] == 25
    # ... and trimmed back to the source frame count on the way out
    out = tmp_path / "out.mp4"
    h.concat_outputs([(part, 20)], out, 24.0)
    assert h.probe_video(out)["frames"] == 20

    # two windows: 10 frames from [0,10) then 10 from [10,20), each padded to 17
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    h.cut_window(src, a, 0, 10, 17, 24.0)
    h.cut_window(src, b, 10, 10, 17, 24.0)
    assert h.probe_video(a)["frames"] == 17 and h.probe_video(b)["frames"] == 17
    h.concat_outputs([(a, 10), (b, 10)], out, 24.0)
    assert h.probe_video(out)["frames"] == 20
