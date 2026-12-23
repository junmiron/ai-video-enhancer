"""Qwen-Image-Edit-2511 AI image edit (the "qwen" model of the AI image edit group): settings
flow, the engine wrapper's command/validation, helper CLI defaults, the image-pipeline dispatch
between Ideogram 4.6 and Qwen, and the Model selector UI (no GPU, no weights)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from aive.core.orchestrator import PipelineConfig
from aive.stages import qwen_edit as qe


def _load_helper():
    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_qwen_edit.py"
    spec = importlib.util.spec_from_file_location("engine_qwen_edit_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- settings / config ----------------------------------------------------------------------


def test_qwen_edit_settings_are_non_content_for_video():
    from aive.config import DEFAULTS, Settings

    assert DEFAULTS["ai_edit_model"] == "ideogram"  # the existing default stays
    assert DEFAULTS["qwen_edit_guidance"] == 4.0
    s = Settings(ideogram_enabled=True, ai_edit_model="qwen", ideogram_prompt="make it snowy",
                 ideogram_steps=40, ideogram_seed=3, qwen_edit_guidance=2.5)
    pc = PipelineConfig.from_settings(s)
    assert pc.ideogram_enabled is True and pc.ai_edit_model == "qwen"
    assert pc.ideogram_steps == 40 and pc.ideogram_seed == 3 and pc.qwen_edit_guidance == 2.5
    # image-only settings: the video pipeline fingerprint never changes
    assert pc.content_fingerprint() == PipelineConfig().content_fingerprint()
    assert PipelineConfig.from_settings(Settings(ai_edit_model="qwen", qwen_edit_guidance=7.0)).content_fingerprint() \
        == PipelineConfig().content_fingerprint()
    # a 0.0 guidance survives the None-check (would be swallowed by `or 4.0`)
    assert PipelineConfig.from_settings(Settings(qwen_edit_guidance=0.0)).qwen_edit_guidance == 0.0


# -- engine wrapper -------------------------------------------------------------------------


def test_qwen_installed_and_hint(tmp_path, monkeypatch):
    vp = tmp_path / "venv_qwen" / "Scripts" / "python.exe"
    app = tmp_path / "apps" / "qwen"
    monkeypatch.setattr(qe, "engine_python", lambda _e: vp)
    monkeypatch.setattr(qe, "engine_app_dir", lambda _e: app)
    assert qe.qwen_edit_installed() is False
    hint = qe.qwen_edit_hint()
    assert "Qwen-Image-Edit-2511" in hint and "setup_engines.py qwen" in hint and "Apache-2.0" in hint

    vp.parent.mkdir(parents=True)
    vp.write_bytes(b"")
    (vp.parent.parent / "Lib" / "site-packages" / "diffusers").mkdir(parents=True)
    w = app / "weights"
    (w / "transformer").mkdir(parents=True)
    (w / "text_encoder").mkdir(parents=True)
    (w / "vae").mkdir(parents=True)
    (w / "model_index.json").write_text("{}")
    (w / "transformer" / "config.json").write_text("{}")
    (w / "text_encoder" / "model.safetensors").write_bytes(b"x")
    assert qe.qwen_edit_installed() is False  # vae weights still missing
    (w / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
    assert qe.qwen_edit_installed() is True


def test_qwen_command_and_validation(tmp_path, monkeypatch):
    vp = tmp_path / "venv_qwen" / "Scripts" / "python.exe"
    app = tmp_path / "apps" / "qwen"
    monkeypatch.setattr(qe, "engine_python", lambda _e: vp)
    monkeypatch.setattr(qe, "engine_app_dir", lambda _e: app)
    cmd = qe.build_qwen_edit_command(tmp_path / "in.png", tmp_path / "out.png", "make it blue",
                                     steps=30, seed=7, guidance=2.5, quant="bf16")
    assert cmd[0] == str(vp) and cmd[1] == "-u" and cmd[2].endswith("engine_qwen_edit.py")
    val = lambda f: cmd[cmd.index(f) + 1]  # noqa: E731
    assert val("--prompt") == "make it blue" and val("--weights-dir") == str(app / "weights")
    assert val("--steps") == "30" and val("--seed") == "7" and val("--guidance") == "2.5"
    assert val("--quant") == "bf16" and val("--device") == "cuda"
    # defaults = the model card's settings
    d = qe.build_qwen_edit_command(tmp_path / "a.png", tmp_path / "b.png", "x")
    assert d[d.index("--steps") + 1] == "40" and d[d.index("--guidance") + 1] == "4"
    assert d[d.index("--quant") + 1] == "nf4"

    with pytest.raises(ValueError, match="prompt"):
        qe.validate_qwen_edit_settings("  ", 40, 4.0)
    with pytest.raises(ValueError, match="steps"):
        qe.validate_qwen_edit_settings("p", 0, 4.0)
    with pytest.raises(ValueError, match="guidance"):
        qe.validate_qwen_edit_settings("p", 40, 0.5)
    qe.validate_qwen_edit_settings("make it blue", 40, 4.0)


def test_helper_defaults_and_args():
    h = _load_helper()
    a = h._parse_args(["--in", "a.png", "--out", "b.png", "--prompt", "p", "--weights-dir", "W"])
    assert a.steps == 40 and a.guidance == 4.0 and a.quant == "nf4" and a.seed == 0
    a2 = h._parse_args(["--in", "a.png", "--out", "b.png", "--prompt", "p", "--weights-dir", "W",
                        "--steps", "20", "--guidance", "2.5", "--quant", "bf16", "--seed", "9"])
    assert a2.steps == 20 and a2.guidance == 2.5 and a2.quant == "bf16" and a2.seed == 9


def test_helper_quant_config_keeps_critical_layers_in_bf16(monkeypatch):
    """NF4 on the whole transformer produced noisy/mottled edits: transformer_blocks.0.img_mod and
    proj_out must stay bf16 (same skip list as the pre-quantized community 4-bit build)."""
    import sys
    import types

    h = _load_helper()
    seen = {}

    class FakePQConfig:
        def __init__(self, **kw):
            seen.update(kw)

    fake = types.ModuleType("diffusers")
    fake.PipelineQuantizationConfig = FakePQConfig
    monkeypatch.setitem(sys.modules, "diffusers", fake)

    class FakeTorch:
        bfloat16 = "bf16"

    cfg = h._quant_config(FakeTorch(), "nf4")
    assert isinstance(cfg, FakePQConfig)
    assert seen["quant_backend"] == "bitsandbytes_4bit"
    assert seen["components_to_quantize"] == ["transformer"]
    kw = seen["quant_kwargs"]
    assert kw["load_in_4bit"] is True and kw["bnb_4bit_quant_type"] == "nf4"
    assert kw["bnb_4bit_compute_dtype"] == "bf16" and kw["bnb_4bit_use_double_quant"] is True
    assert kw["llm_int8_skip_modules"] == ["transformer_blocks.0.img_mod", "proj_out"]
    assert h._quant_config(FakeTorch(), "bf16") is None


def test_qwen_edit_validates_and_runs_the_helper(monkeypatch, tmp_path):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "engines"))
    frame = np.full((64, 96, 3), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match="prompt"):
        qe.qwen_edit(frame, "   ")
    with pytest.raises(RuntimeError, match="setup_engines.py qwen"):
        qe.qwen_edit(frame, "make it blue")

    monkeypatch.setattr(qe, "qwen_edit_installed", lambda: True)
    seen = {}

    def fake_run(cmd, control=None, timeout=None, what="", engine="", tag=""):
        seen["cmd"] = cmd
        seen["what"] = what and what
        out = Path(cmd[cmd.index("--out") + 1])
        from PIL import Image

        # the helper writes its result at the input size (the pipeline generates at ~1 MP)
        Image.fromarray(np.full((64, 96, 3), 220, dtype=np.uint8)).save(out)
        return 0, ["PROGRESS 1.0000 done"]

    monkeypatch.setattr(qe, "_run_helper", fake_run)
    res = qe.qwen_edit(frame, "make it blue", steps=32, seed=4, guidance=2.0)
    assert res.shape == (64, 96, 3) and res.dtype == np.uint8 and int(res[0, 0, 0]) == 220
    assert seen["what"] == "Qwen-Image-Edit"
    cmd = seen["cmd"]
    assert cmd[cmd.index("--steps") + 1] == "32" and cmd[cmd.index("--guidance") + 1] == "2"
    assert cmd[cmd.index("--seed") + 1] == "4" and cmd[cmd.index("--quant") + 1] == "nf4"

    # a non-zero helper exit becomes a RuntimeError with the helper's tail
    monkeypatch.setattr(qe, "_run_helper", lambda *a, **k: (5, ["ERROR ERROR boom", "ERROR Qwen failed"]))
    with pytest.raises(RuntimeError, match="Qwen-Image-Edit failed \\(rc=5\\)"):
        qe.qwen_edit(frame, "make it blue")


# -- image pipeline dispatch -------------------------------------------------------------------


def test_image_pipeline_dispatches_on_ai_edit_model(monkeypatch, tmp_path):
    from PIL import Image
    from aive.config import Settings
    from aive.core.image_pipeline import run_image_pipeline
    from aive.stages import ideogram as ig

    src = tmp_path / "in.png"
    Image.fromarray(np.full((64, 96, 3), 90, dtype=np.uint8)).save(src)
    calls = {"qwen": 0, "ideogram": 0}

    def fake_qwen(frame, prompt, **kw):
        calls["qwen"] += 1
        calls["qwen_kw"] = dict(prompt=prompt, **kw)
        return np.full_like(frame, 200)

    def fake_ideo(frame, prompt, **kw):
        calls["ideogram"] += 1
        calls["ideo_kw"] = dict(prompt=prompt, **kw)
        return np.full_like(frame, 210)

    monkeypatch.setattr(qe, "qwen_edit", fake_qwen)
    monkeypatch.setattr(ig, "ideogram_edit", fake_ideo)

    events: list = []

    def emit(ev):
        events.append(type(ev).__name__ + ":" + getattr(ev, "stage", ""))

    s = Settings(ideogram_enabled=True, ai_edit_model="qwen", ideogram_prompt="add snow",
                 ideogram_steps=40, ideogram_seed=3, qwen_edit_guidance=2.5, image_output_format="png")
    out = tmp_path / "qwen.png"
    res = run_image_pipeline("t", src, out, PipelineConfig.from_settings(s), emit=emit)
    assert calls["qwen"] == 1 and calls["ideogram"] == 0
    assert calls["qwen_kw"]["prompt"] == "add snow" and calls["qwen_kw"]["steps"] == 40
    assert calls["qwen_kw"]["guidance"] == 2.5 and calls["qwen_kw"]["seed"] == 3
    assert any(e.startswith("StageStarted:qwen_edit") for e in events)
    assert any(e.startswith("StageFinished:qwen_edit") for e in events)
    assert not any("ideogram" in e for e in events)
    with Image.open(out) as im:
        assert im.size == (96, 64)
        assert int(np.asarray(im.convert("RGB"))[0, 0, 0]) == 200
    assert res["output_width"] == 96 and res["output_height"] == 64

    # the default model is still Ideogram 4.6 (with its own variant/steps/snapback)
    s2 = Settings(ideogram_enabled=True, ideogram_prompt="add snow", ideogram_variant="nf4",
                  ideogram_steps=12, ideogram_snapback=False, image_output_format="png")
    out2 = tmp_path / "ideo.png"
    run_image_pipeline("t2", src, out2, PipelineConfig.from_settings(s2), emit=emit)
    assert calls["ideogram"] == 1 and calls["qwen"] == 1
    assert calls["ideo_kw"]["variant"] == "nf4" and calls["ideo_kw"]["steps"] == 12
    assert calls["ideo_kw"]["snapback"] is False


# -- UI ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_ai_edit_model_selector(qapp):
    from aive.config import Settings
    from aive.ui.pages.settings_page import GROUP_IDEOGRAM, SettingsPage

    assert "Qwen-Image-Edit" in GROUP_IDEOGRAM and "Ideogram 4.6" in GROUP_IDEOGRAM
    sp = SettingsPage(scroll=False)
    assert GROUP_IDEOGRAM in sp.group_titles()
    assert sp.minimumSizeHint().width() < 1000
    models = [sp.ai_edit_model_combo.itemData(i) for i in range(sp.ai_edit_model_combo.count())]
    assert models == ["ideogram", "qwen"]

    sp.load(Settings())
    assert sp.ai_edit_model_combo.currentData() == "ideogram" and sp.ideogram_steps_spin.value() == 12
    # disabled while the edit is off (the selector too)
    assert not sp.ai_edit_model_combo.isEnabled() and not sp.ideogram_steps_spin.isEnabled()
    assert not sp.qwen_guidance_spin.isEnabled() and not sp.ideogram_variant_combo.isEnabled()

    sp.ideogram_cb.setChecked(True)
    # Ideogram: variant + snapback on, guidance off
    assert sp.ai_edit_model_combo.isEnabled() and sp.ideogram_variant_combo.isEnabled()
    assert sp.ideogram_snapback_cb.isEnabled() and not sp.qwen_guidance_spin.isEnabled()
    assert not sp.qwen_guidance_lbl.isEnabled() and sp.ideogram_steps_spin.isEnabled()

    # switching to Qwen-Image-Edit: steps default 12 -> 40, variant/snapback off, guidance on
    sp.ai_edit_model_combo.setCurrentIndex(models.index("qwen"))
    assert sp.ideogram_steps_spin.value() == 40
    assert not sp.ideogram_variant_combo.isEnabled() and not sp.ideogram_snapback_cb.isEnabled()
    assert sp.qwen_guidance_spin.isEnabled() and sp.qwen_guidance_lbl.isEnabled()
    assert sp.ideogram_prompt_edit.isEnabled() and sp.ideogram_seed_spin.isEnabled()

    # a manually chosen step count is kept when switching the model back and forth
    sp.ideogram_steps_spin.setValue(24)
    sp.ai_edit_model_combo.setCurrentIndex(models.index("ideogram"))
    assert sp.ideogram_steps_spin.value() == 24
    sp.ideogram_steps_spin.setValue(12)
    sp.ai_edit_model_combo.setCurrentIndex(models.index("qwen"))
    assert sp.ideogram_steps_spin.value() == 40  # back at the default -> follows the model again

    sp.ideogram_prompt_edit.setText("  add snow  ")
    sp.qwen_guidance_spin.setValue(2.5)
    data = sp.collect()
    assert data["ai_edit_model"] == "qwen" and data["qwen_edit_guidance"] == 2.5
    assert data["ideogram_steps"] == 40 and data["ideogram_prompt"] == "add snow"

    sp.load(Settings(ideogram_enabled=True, ai_edit_model="qwen", ideogram_prompt="make it warm",
                     ideogram_steps=28, ideogram_seed=6, qwen_edit_guidance=3.0))
    assert sp.ai_edit_model_combo.currentData() == "qwen"
    assert sp.ideogram_steps_spin.value() == 28 and sp.qwen_guidance_spin.value() == 3.0
    assert sp.ideogram_prompt_edit.text() == "make it warm"
    assert sp.qwen_guidance_spin.isEnabled() and not sp.ideogram_variant_combo.isEnabled()
    sp.deleteLater()
