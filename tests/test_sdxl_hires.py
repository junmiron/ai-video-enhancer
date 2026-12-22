"""SDXL 'HiRes Fix' detail pass (tiled img2img at low denoise, Ultimate SD Upscale style):
registry wiring, helper arguments, tiling maths and settings plumbing (no GPU)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from aive.models.registry import get_model
from aive.stages.upscale import engine_runner as er
from aive.stages.upscale.stage import SRPassConfig, UpscaleConfig, UpscaleStage


def _load_stream_helper():
    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_stream.py"
    spec = importlib.util.spec_from_file_location("engine_stream_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sdxl_models_registered():
    for name, scale in (("sdxl_hires_x2", 2), ("sdxl_hires_x4", 4)):
        spec = er.ENGINE_SPECS[name]
        assert spec.engine == "sdxl" and spec.scale == scale and spec.kind == "stream"
        info = get_model(name, task="sr")
        assert info.kind == "engine"
        assert "OpenRAIL" in info.license
    assert er.engine_venv("sdxl") == "diffusion"
    assert "setup_engines.py diffusion" in er.engine_hint("sdxl_hires_x2")


def test_sdxl_not_installed_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "nope"))
    assert er.engine_installed("sdxl_hires_x2") is False
    with pytest.raises(RuntimeError, match="setup_engines.py diffusion"):
        er.EngineStreamRunner("sdxl_hires_x2", 64, 48, 2)


def test_sdxl_tiling_maths():
    h = _load_stream_helper()
    pos = h._sdxl_tile_positions
    assert pos(1024, 1024, 128) == [0]
    assert pos(640, 1024, 128) == [0]
    assert pos(1280, 1024, 128) == [0, 256]
    assert pos(1920, 1024, 128) == [0, 896]
    assert pos(2560, 1024, 128) == [0, 896, 1536]
    assert pos(512, 512, 64) == [0]
    for total in (1025, 1500, 3000):
        starts = pos(total, 1024, 128)
        assert starts[0] == 0 and starts[-1] == total - 1024
        assert all(b - a <= 1024 - 128 for a, b in zip(starts, starts[1:]))
    f = h._sdxl_feather(1024, 1024, 128)
    assert f.shape == (1024, 1024) and f.dtype == np.float32
    assert f[512, 512] == pytest.approx(1.0)
    assert f[0, 512] == pytest.approx(0.05) and f[512, 0] == pytest.approx(0.05)
    assert f[0, 0] == pytest.approx(0.05 * 0.05, rel=1e-4)
    assert (h._sdxl_feather(4, 4, 128) > 0).all()


def _fake_sdxl_env(tmp_path, monkeypatch):
    """Fake engine venv/app + echo helper that records its argv and upscales frames by --u."""
    app = tmp_path / "diffusion"
    app.mkdir()
    argv_file = tmp_path / "argv.json"
    script = tmp_path / "echo_engine.py"
    script.write_text(
        "import json, struct, sys\n"
        "args = sys.argv[1:]\n"
        "def val(f): return args[args.index(f) + 1]\n"
        "w, h, u = int(val('--w')), int(val('--h')), int(val('--u'))\n"
        f"open({str(argv_file)!r}, 'w').write(json.dumps(args))\n"
        "inp, out = sys.stdin.buffer, sys.stdout.buffer\n"
        "while True:\n"
        "    hdr = inp.read(4)\n"
        "    if not hdr: break\n"
        "    n = struct.unpack('<I', hdr)[0]\n"
        "    if n == 0: out.write(struct.pack('<I', 0)); out.flush(); continue\n"
        "    if n == 0xFFFFFFFF: break\n"
        "    data = inp.read(n)\n"
        "    frame = bytearray()\n"
        "    row = bytes(data)\n"
        "    # nearest upscale: each pixel -> u x u block (rows of w*3 bytes -> w*u*3)\n"
        "    up_rows = []\n"
        "    for y in range(h):\n"
        "        r = row[y*w*3:(y+1)*w*3]\n"
        "        r2 = b''.join(r[x*3:x*3+3] * u for x in range(w))\n"
        "        up_rows.extend([r2] * u)\n"
        "    payload = b''.join(up_rows)\n"
        "    out.write(struct.pack('<I', len(payload))); out.write(payload); out.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(er, "engine_python", lambda engine: Path(sys.executable))
    monkeypatch.setattr(er, "engine_app_dir", lambda engine: app)
    monkeypatch.setattr(er, "engine_installed", lambda name: True)
    monkeypatch.setattr(er, "_helper", lambda name: script)
    return argv_file


def test_sdxl_stage_passes_options_to_helper(tmp_path, monkeypatch):
    argv_file = _fake_sdxl_env(tmp_path, monkeypatch)
    w, h = 8, 6
    cfg = UpscaleConfig(
        enabled=True, model="sdxl_hires_x2", scale=2,
        passes=[SRPassConfig(model="sdxl_hires_x2", scale=2)],
        sdxl_prompt="crisp film grain", sdxl_negative="blurry", sdxl_denoise=0.25, sdxl_steps=20,
        sdxl_cfg=4.5, sdxl_tile=768, sdxl_overlap=96, sdxl_seed=7,
    )
    stage = UpscaleStage(cfg)

    class Ctx:
        width, height, control = w, h, None

    frames = [np.full((h, w, 3), i * 40, dtype=np.uint8) for i in range(2)]
    out = list(stage.process(iter(frames), Ctx()))
    stage.unload()
    assert len(out) == 2 and out[0].shape == (h * 2, w * 2, 3)
    argv = json.loads(argv_file.read_text())
    def val(flag):
        return argv[argv.index(flag) + 1]
    assert val("--engine") == "sdxl" and val("--u") == "2"
    assert val("--denoise") == "0.250" and val("--steps") == "20" and val("--cfg") == "4.50"
    assert val("--prompt") == "crisp film grain" and val("--negative") == "blurry"
    assert val("--sdxl-tile") == "768" and val("--sdxl-overlap") == "96" and val("--seed") == "7"


def test_sdxl_detail_only_scale_one(tmp_path, monkeypatch):
    """1x = detail pass at the same resolution (the helper's --u is its Lanczos factor)."""
    argv_file = _fake_sdxl_env(tmp_path, monkeypatch)
    w, h = 8, 6
    cfg = UpscaleConfig(enabled=True, model="sdxl_hires_x2", scale=1,
                        passes=[SRPassConfig(model="sdxl_hires_x2", scale=1)])
    stage = UpscaleStage(cfg)

    class Ctx:
        width, height, control = w, h, None

    out = list(stage.process(iter([np.zeros((h, w, 3), dtype=np.uint8)]), Ctx()))
    stage.unload()
    assert len(out) == 1 and out[0].shape == (h, w, 3)  # no upscale
    argv = json.loads(argv_file.read_text())
    assert argv[argv.index("--u") + 1] == "1"
    # 4x on the x2 model: the helper does Lanczos x4 itself (no post resize)
    stage = UpscaleStage(UpscaleConfig(enabled=True, model="sdxl_hires_x2", scale=4,
                                       passes=[SRPassConfig(model="sdxl_hires_x2", scale=4)]))
    out = list(stage.process(iter([np.zeros((h, w, 3), dtype=np.uint8)]), Ctx()))
    stage.unload()
    assert out[0].shape == (h * 4, w * 4, 3)
    assert json.loads(argv_file.read_text())[json.loads(argv_file.read_text()).index("--u") + 1] == "4"


def test_sdxl_hires_checkbox_appends_pass():
    """The 'Enable SDXL HiRes Fix' checkbox adds the pass after the upscale passes (or alone)."""
    from aive.config import DEFAULTS, Settings
    from aive.core.orchestrator import PipelineConfig

    assert DEFAULTS["sdxl_hires_enabled"] is False and DEFAULTS["sdxl_hires_scale"] == 1
    # SR + SDXL pass: primary pass kept, SDXL appended last at 1x (detail only)
    pc = PipelineConfig(sr_enabled=True, sr_model="seedvr_anime", sr_scale=4,
                        sdxl_hires_enabled=True, sdxl_hires_scale=1)
    uc = pc.upscale_config()
    assert [(p.model, p.scale) for p in uc.passes] == [("seedvr_anime", 4), ("sdxl_hires_x2", 1)]
    # explicit multi-pass staging: SDXL goes after the staged passes; scale 3+ uses the x4 entry
    pc = PipelineConfig(sr_enabled=True, sr_model="nerve_x2", sr_scale=2,
                        sr_passes=[{"model": "nerve_x2", "scale": 2}, {"model": "nerve_x2", "scale": 2}],
                        sdxl_hires_enabled=True, sdxl_hires_scale=3)
    uc = pc.upscale_config()
    assert [(p.model, p.scale) for p in uc.passes] == [("nerve_x2", 2), ("nerve_x2", 2), ("sdxl_hires_x4", 3)]
    # checkbox off -> unchanged legacy passes (empty = single pass from sr_model/sr_scale)
    assert PipelineConfig(sr_enabled=True, sr_model="nerve_x2", sr_scale=2).upscale_config().passes == []
    # SR off + SDXL on -> the upscale stage runs with just the SDXL pass
    pc = PipelineConfig(sr_enabled=False, sdxl_hires_enabled=True, sdxl_hires_scale=2)
    uc = pc.upscale_config()
    assert uc is not None and [(p.model, p.scale) for p in uc.passes] == [("sdxl_hires_x2", 2)]
    # both off -> no upscale stage
    assert PipelineConfig(sr_enabled=False).upscale_config() is None
    # settings -> pipeline config flow + fingerprint
    s = Settings(sr_enabled=False, sdxl_hires_enabled=True, sdxl_hires_scale=1)
    pc = PipelineConfig.from_settings(s)
    assert pc.sdxl_hires_enabled is True and pc.sdxl_hires_scale == 1
    assert PipelineConfig.from_settings(Settings(sdxl_hires_enabled=True)).content_fingerprint() != \
        PipelineConfig.from_settings(Settings()).content_fingerprint()


def test_sdxl_hires_only_pass_through_stage(tmp_path, monkeypatch):
    """SR off + SDXL checkbox on: the stage runs the SDXL helper alone at the chosen scale."""
    from aive.core.orchestrator import PipelineConfig

    argv_file = _fake_sdxl_env(tmp_path, monkeypatch)
    w, h = 8, 6
    pc = PipelineConfig(sr_enabled=False, sdxl_hires_enabled=True, sdxl_hires_scale=1)
    stage = UpscaleStage(pc.upscale_config())

    class Ctx:
        width, height, control = w, h, None

    out = list(stage.process(iter([np.zeros((h, w, 3), dtype=np.uint8)]), Ctx()))
    stage.unload()
    assert len(out) == 1 and out[0].shape == (h, w, 3)
    argv = json.loads(argv_file.read_text())
    assert argv[argv.index("--engine") + 1] == "sdxl" and argv[argv.index("--u") + 1] == "1"


def test_sdxl_settings_flow():
    from aive.config import DEFAULTS, Settings
    from aive.core.orchestrator import PipelineConfig

    assert DEFAULTS["sdxl_denoise"] == 0.30 and DEFAULTS["sdxl_steps"] == 25
    assert DEFAULTS["sdxl_tile"] == 1024 and DEFAULTS["sdxl_overlap"] == 128 and DEFAULTS["sdxl_seed"] == 42
    s = Settings(
        sr_enabled=True, sr_model="seedvr_anime", sr_scale=4,
        sr_passes=[{"model": "seedvr_anime", "scale": 4}, {"model": "sdxl_hires_x2", "scale": 2}],
        sdxl_prompt="crisp texture", sdxl_negative="jpeg", sdxl_denoise=0.35, sdxl_steps=30,
        sdxl_cfg=6.0, sdxl_tile=768, sdxl_overlap=64, sdxl_seed=99,
    )
    pc = PipelineConfig.from_settings(s)
    assert pc.sdxl_prompt == "crisp texture" and pc.sdxl_denoise == 0.35 and pc.sdxl_seed == 99
    uc = pc.upscale_config()
    assert uc.sdxl_prompt == "crisp texture" and uc.sdxl_negative == "jpeg"
    assert (uc.sdxl_denoise, uc.sdxl_steps, uc.sdxl_cfg) == (0.35, 30, 6.0)
    assert (uc.sdxl_tile, uc.sdxl_overlap, uc.sdxl_seed) == (768, 64, 99)
    pc2 = PipelineConfig.from_settings(Settings(sr_enabled=True, sr_model="seedvr_anime", sdxl_denoise=0.45))
    assert pc.content_fingerprint() != pc2.content_fingerprint()


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_sdxl_round_trip(qapp):
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    page.sdxl_prompt_edit.setText("  crisp detail  ")
    page.sdxl_negative_edit.setText("blurry")
    page.sdxl_denoise_spin.setValue(0.40)
    page.sdxl_steps_spin.setValue(30)
    page.sdxl_cfg_spin.setValue(6.5)
    tiles = [page.sdxl_tile_combo.itemData(i) for i in range(page.sdxl_tile_combo.count())]
    assert tiles == [512, 768, 1024]
    page.sdxl_tile_combo.setCurrentIndex(tiles.index(768))
    page.sdxl_overlap_spin.setValue(64)
    page.sdxl_seed_spin.setValue(1234)
    # the checkbox + scale combo control the standalone detail pass
    assert page.sdxl_hires_cb.isChecked() is False
    page.sdxl_hires_cb.setChecked(True)
    scales = [page.sdxl_hires_scale_combo.itemData(i) for i in range(page.sdxl_hires_scale_combo.count())]
    assert scales == [1, 2, 3, 4]
    page.sdxl_hires_scale_combo.setCurrentIndex(scales.index(2))
    # the 1x (detail only) scale is offered for the SDXL models, not for other models
    models = [page.sr_combo.itemData(i) for i in range(page.sr_combo.count())]
    page.sr_combo.setCurrentIndex(models.index("sdxl_hires_x2"))
    assert page.scale_combo.model().item(0).isEnabled() is True
    page.sr_combo.setCurrentIndex(models.index("realesrgan_x4plus"))
    assert page.scale_combo.model().item(0).isEnabled() is False
    data = page.collect()
    assert data["sdxl_prompt"] == "crisp detail" and data["sdxl_negative"] == "blurry"
    assert data["sdxl_denoise"] == pytest.approx(0.40) and data["sdxl_steps"] == 30
    assert data["sdxl_cfg"] == pytest.approx(6.5) and data["sdxl_tile"] == 768
    assert data["sdxl_overlap"] == 64 and data["sdxl_seed"] == 1234
    assert data["sdxl_hires_enabled"] is True and data["sdxl_hires_scale"] == 2
    page.deleteLater()
