"""Image widescreen outpainting with Ideogram 4.6 + the Outpaint LoRA
(ausboss/Ideogram-4.6-Dev-Outpaint-LoRA): canvas maths, the helper's LoRA loader, the helper
command, stage wiring, settings flow, the UI group and the image pipeline (no GPU)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from aive.core.orchestrator import PipelineConfig, StageContext
from aive.stages.widescreen import ideogram_outpaint as io_
from aive.stages.widescreen.stage import WidescreenConfig, WidescreenStage


def _load_helper():
    path = Path(__file__).resolve().parents[1] / "engines" / "helpers" / "engine_ideogram.py"
    spec = importlib.util.spec_from_file_location("engine_ideogram_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- canvas planning (pure maths) ---------------------------------------------------------


def test_outpaint_prompt_is_the_lora_trigger():
    assert io_.outpaint_prompt("") == io_.IDEOGRAM_OUTPAINT_PROMPT
    assert io_.outpaint_prompt("   ") == io_.IDEOGRAM_OUTPAINT_PROMPT
    assert io_.outpaint_prompt(" the beach continues ") == io_.IDEOGRAM_OUTPAINT_PROMPT + " the beach continues"
    assert io_.IDEOGRAM_OUTPAINT_PROMPT.startswith("Outpaint the image:")


def test_plan_canvas_4_3_to_16_9():
    # 1024x768 (0.79 MP) -> 16:9 target 1364x768 (1.05 MP, within the trained 0.9-1.5 MP range)
    plan = io_.plan_canvas(1024, 768, 1364, 768)
    assert plan["scale"] == 1.0
    assert plan["canvas_w"] % 32 == 0 and plan["canvas_h"] % 32 == 0
    assert plan["canvas_h"] == 768 and 1344 <= plan["canvas_w"] <= 1408
    x0, y0, sw, sh = plan["src_canvas"]
    assert (y0, sh, sw) == (0, 768, 1024) and x0 == (plan["canvas_w"] - 1024) // 2
    # the source lands at full resolution in the target-size result
    assert plan["src_target"] == ((1364 - 1024) // 2, 0, 1024, 768)


def test_plan_canvas_caps_megapixels_and_keeps_min_side():
    # 1:1 1024x1024 -> 16:9 1820x1024 = 1.86 MP > 1.4 MP: the canvas is scaled down
    plan = io_.plan_canvas(1024, 1024, 1820, 1024)
    mp = plan["canvas_w"] * plan["canvas_h"] / 1e6
    assert plan["scale"] < 1.0 and 1.2 <= mp <= 1.5
    assert plan["canvas_w"] % 32 == 0 and plan["canvas_h"] % 32 == 0
    x0, _, sw, sh = plan["src_canvas"]
    assert sw == sh == plan["canvas_h"]  # square source spans the full canvas height
    assert x0 == (plan["canvas_w"] - sw) // 2
    assert plan["target_w"] == 1820 and plan["target_h"] == 1024
    assert plan["src_target"][2] == 1024 and plan["src_target"][3] == 1024

    # portrait 720x1280 -> 16:9 (2276x1280, 2.9 MP)
    p2 = io_.plan_canvas(720, 1280, 2276, 1280)
    assert p2["canvas_w"] * p2["canvas_h"] / 1e6 <= 1.5
    assert p2["src_canvas"][2] == round(720 * p2["canvas_h"] / 1280)

    # tiny source: the canvas is kept at least 256 px per side
    p3 = io_.plan_canvas(160, 120, 212, 120)
    assert p3["canvas_w"] >= 256 and p3["canvas_h"] >= 256
    assert p3["canvas_w"] % 32 == 0 and p3["canvas_h"] % 32 == 0


def test_make_canvas_and_mask():
    frame = np.full((120, 160, 3), 40, dtype=np.uint8)
    frame[:20] = (200, 10, 10)
    plan = io_.plan_canvas(160, 120, 212, 120)
    canvas, mask = io_.make_canvas(frame, plan)
    cw, ch = plan["canvas_w"], plan["canvas_h"]
    assert canvas.shape == (ch, cw, 3) and mask.shape == (ch, cw)
    x0, y0, sw, sh = plan["src_canvas"]
    assert (canvas[:5, :5] == io_.GRAY_VALUE).all()  # padding is flat #808080
    assert (mask[:5, :5] == 255).all() and (mask[y0 + 1 : y0 + sh - 1, x0 + 1 : x0 + sw - 1] == 0).all()
    assert (mask[y0, x0] == 0) and (mask[y0 + sh - 1, x0 + sw - 1] == 0)
    assert (canvas[y0 + sh // 2, x0 + sw // 2] == 40).all()  # source in the middle
    assert (canvas[y0 + 2, x0 + sw // 2] == (200, 10, 10)).all()  # top of the source at y0


def test_finish_outpaint_restores_the_original_pixels():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(768, 1024, 3), dtype=np.uint8)
    target_w, target_h = 1364, 768
    plan = io_.plan_canvas(1024, 768, target_w, target_h)
    # the "model output" is a constant bright canvas at the planned canvas size
    generated = np.full((plan["canvas_h"], plan["canvas_w"], 3), 250, dtype=np.uint8)
    out = io_.finish_outpaint(generated, frame, plan)
    assert out.shape == (target_h, target_w, 3) and out.dtype == np.uint8
    x0, y0, sw, sh = plan["src_target"]
    inner = out[y0 + 1 : y0 + sh - 1, x0 + 40 : x0 + sw - 40]
    assert np.array_equal(inner, frame[1 : sh - 1, 40 : sw - 40])  # untouched original
    assert (out[:, : x0 - 2] == 250).all() and (out[:, x0 + sw + 2 :] == 250).all()  # generated wings
    # the seam inside the source edge is a blend, not a hard cut
    seam = out[sh // 2, x0 : x0 + io_.FEATHER_PX]
    assert seam[0].min() > frame[sh // 2, 0].min() and not np.array_equal(seam[0], frame[sh // 2, 0])


def test_ideogram_outpaint_frame_plans_runs_and_pastes(monkeypatch):
    calls = {}

    def fake_edit(canvas, mask, prompt, **kw):
        calls.update(canvas=canvas, mask=mask, prompt=prompt, **kw)
        assert (canvas.shape[:2] == mask.shape[:2])
        return np.full(canvas.shape, 200, dtype=np.uint8)

    monkeypatch.setattr(io_, "ideogram_outpaint_edit", fake_edit)
    frame = np.full((512, 768, 3), 30, dtype=np.uint8)
    out = io_.ideogram_outpaint_frame(frame, 912, 512, prompt="palms and sea", strength=0.75, seed=7)
    assert out.shape == (512, 912, 3)
    assert calls["prompt"] == io_.outpaint_prompt("palms and sea")
    assert calls["strength"] == 0.75 and calls["seed"] == 7 and calls["variant"] == "fp8"
    assert calls["canvas"].shape[:2] == calls["mask"].shape[:2]
    assert (calls["canvas"][:4, :4] == io_.GRAY_VALUE).all() and (calls["mask"][:4, :4] == 255).all()
    plan = io_.plan_canvas(768, 512, 912, 512)
    x0, _, sw, sh = plan["src_target"]
    assert np.array_equal(out[sh // 2, x0 + 60 : x0 + sw - 60], frame[sh // 2, 60 : sw - 60])


# -- the engine wrapper (aive/stages/ideogram.py) ------------------------------------------


def test_outpaint_command_has_lora_and_mask(monkeypatch):
    from aive.stages import ideogram as ide

    monkeypatch.setattr(ide, "engine_python", lambda eng: Path("C:/venv/python.exe"))
    monkeypatch.setattr(ide, "_helper", lambda name: Path("C:/helpers") / name)
    monkeypatch.setattr(ide, "engine_app_dir", lambda eng: Path("C:/engines/apps/ideogram"))
    monkeypatch.setattr(ide, "ideogram_weights_dir", lambda variant="fp8": Path("C:/w/fp8"))
    cmd = ide.build_outpaint_command(Path("c.png"), Path("o.png"), Path("m.png"),
                                     "Outpaint the image: ...", seed=11, strength=0.5)
    val = lambda flag: cmd[cmd.index(flag) + 1]  # noqa: E731
    assert val("--lora").replace("\\", "/").endswith("loras/outpaint/ideogram-4.6-dev-outpaint.safetensors")
    assert val("--lora-strength") == "0.5" and val("--outpaint-mask") == "m.png"
    assert "--no-snapback" in cmd  # the helper runs the mask Snapback itself
    assert val("--prompt") == "Outpaint the image: ..." and val("--seed") == "11"
    assert val("--weights-dir").endswith("fp8") and val("--steps") == "12"


def test_outpaint_edit_validates_before_running(monkeypatch, tmp_path):
    from aive.stages import ideogram as ide

    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "engines"))
    canvas = np.zeros((256, 512, 3), dtype=np.uint8)
    mask = np.zeros((256, 512), dtype=np.uint8)
    with pytest.raises(ValueError, match="prompt"):
        ide.ideogram_outpaint_edit(canvas, mask, "  ")
    with pytest.raises(RuntimeError, match="setup_engines.py ideogram"):
        ide.ideogram_outpaint_edit(canvas, mask, "Outpaint the image: x")

    # engine present, LoRA missing -> hints the download
    monkeypatch.setattr(ide, "ideogram_installed", lambda variant="fp8": True)
    with pytest.raises(RuntimeError, match="Outpaint LoRA"):
        ide.ideogram_outpaint_edit(canvas, mask, "Outpaint the image: x")
    lora = ide.ideogram_outpaint_lora()
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"x")
    assert ide.ideogram_outpaint_lora().is_file()
    with pytest.raises(ValueError, match="at least 256 px"):
        ide.ideogram_outpaint_edit(np.zeros((128, 512, 3), np.uint8), np.zeros((128, 512), np.uint8),
                                   "Outpaint the image: x")
    with pytest.raises(ValueError, match="does not match the canvas"):
        ide.ideogram_outpaint_edit(canvas, np.zeros((100, 100), np.uint8), "Outpaint the image: x")


def test_outpaint_hint_and_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("AIVE_ENGINES_DIR", str(tmp_path / "engines"))
    assert io_.outpaint_ready() is False
    assert "setup_engines.py ideogram" in io_.outpaint_hint()
    assert "Ideogram-4.6-Dev-Outpaint-LoRA" in io_.outpaint_hint()


# -- stage wiring -----------------------------------------------------------------------------


def test_stage_ideogram_outpaint_single_image(monkeypatch):
    calls = {}

    def fake_frame(frame, tw, th, **kw):
        calls.update(frame=frame.shape, tw=tw, th=th, **kw)
        return np.zeros((th, tw, 3), dtype=np.uint8)

    monkeypatch.setattr(io_, "ideogram_outpaint_frame", fake_frame)
    cfg = WidescreenConfig(enabled=True, target_aspect="16:9", mode="ideogram_outpaint",
                           outpaint_prompt="more sky", outpaint_seed=5, outpaint_strength=0.75,
                           outpaint_variant="nf4")
    stage = WidescreenStage(cfg)
    ctx = StageContext(width=320, height=240, fps="1")
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    out = list(stage.process(iter([img]), ctx))
    tw, th = stage.output_dims(ctx)
    assert len(out) == 1 and out[0].shape == (th, tw, 3)
    assert calls["frame"] == (240, 320, 3) and (calls["tw"], calls["th"]) == (tw, th)
    assert calls["prompt"] == "more sky" and calls["seed"] == 5 and calls["strength"] == 0.75
    assert calls["variant"] == "nf4"


def test_stage_ideogram_outpaint_refuses_video_and_passes_wide_images(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the engine must not run for a video or an already-wide image")

    monkeypatch.setattr(io_, "ideogram_outpaint_frame", boom)
    stage = WidescreenStage(WidescreenConfig(enabled=True, target_aspect="16:9", mode="ideogram_outpaint"))
    ctx = StageContext(width=320, height=240, fps="24")
    with pytest.raises(ValueError, match="single images"):
        list(stage.process(iter([np.zeros((240, 320, 3), np.uint8)] * 3), ctx))
    # already 16:9 -> pass-through
    wide_ctx = StageContext(width=1280, height=720, fps="1")
    img = np.zeros((720, 1280, 3), np.uint8)
    assert [f.shape for f in stage.process(iter([img]), wide_ctx)] == [(720, 1280, 3)]


# -- settings / config flow ---------------------------------------------------------------------


def test_widescreen_ideogram_outpaint_settings_flow():
    from aive.config import DEFAULTS, Settings

    assert DEFAULTS["widescreen_outpaint_strength"] == 0.5
    assert DEFAULTS["widescreen_mode"] == "anamorphic_smart"
    s = Settings(widescreen_enabled=True, widescreen_mode="ideogram_outpaint", widescreen_target_aspect="16:9",
                 widescreen_outpaint_prompt="palms and sea", widescreen_outpaint_seed=7,
                 widescreen_outpaint_strength=0.75, ideogram_variant="nf4")
    pc = PipelineConfig.from_settings(s)
    wc = pc.widescreen_config()
    assert wc.mode == "ideogram_outpaint" and wc.outpaint_prompt == "palms and sea"
    assert wc.outpaint_seed == 7 and wc.outpaint_strength == 0.75 and wc.outpaint_variant == "nf4"
    # 0.0 must survive (0 = plain Ideogram 4.6, no LoRA)
    pc0 = PipelineConfig.from_settings(Settings(widescreen_enabled=True, widescreen_mode="ideogram_outpaint",
                                                widescreen_outpaint_strength=0.0))
    assert pc0.widescreen_config().outpaint_strength == 0.0
    # prompt + strength change pixels -> job fingerprint
    base = PipelineConfig.from_settings(Settings(widescreen_enabled=True, widescreen_mode="ideogram_outpaint"))
    other = PipelineConfig.from_settings(Settings(widescreen_enabled=True, widescreen_mode="ideogram_outpaint",
                                                  widescreen_outpaint_strength=1.0))
    assert base.content_fingerprint() != other.content_fingerprint()


# -- helper: LoRA loader -------------------------------------------------------------------------


def test_helper_lora_key_parsing_and_args():
    h = _load_helper()
    keys = [
        "diffusion_model.layers.0.adaln_modulation.lora_A.weight",
        "diffusion_model.layers.0.adaln_modulation.lora_B.weight",
        "diffusion_model.layers.12.attention.qkv.lora_A.weight",
        "diffusion_model.layers.12.attention.qkv.lora_B.weight",
        "diffusion_model.layers.3.attention.o.lora_A.weight",  # orphan: no B
        "something.else",
    ]
    assert h.lora_module_paths(keys) == ["layers.0.adaln_modulation", "layers.12.attention.qkv"]
    a = h._parse_args(["--in", "a.png", "--out", "b.png", "--prompt", "p", "--weights-dir", "W"])
    assert a.lora == [] and a.lora_strength == 0.5 and a.outpaint_mask == ""
    a2 = h._parse_args(["--in", "a.png", "--out", "b.png", "--prompt", "p", "--weights-dir", "W",
                        "--lora", "x.safetensors", "--lora-strength", "1.0", "--outpaint-mask", "m.png"])
    assert a2.lora == ["x.safetensors"] and a2.lora_strength == 1.0 and a2.outpaint_mask == "m.png"


def test_helper_apply_lora_weights_deltas():
    torch = pytest.importorskip("torch")
    h = _load_helper()

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(4, 12, bias=False)
            self.o = torch.nn.Linear(4, 4, bias=False)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attn()

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Block(), Block()])

    torch.manual_seed(0)
    tf = Transformer().eval()
    x = torch.randn(3, 4)
    base_out = tf.layers[1].attention.qkv(x).detach().clone()

    g = torch.Generator().manual_seed(1)
    a = torch.randn(2, 4, generator=g)
    b = torch.randn(12, 2, generator=g)
    state = {
        "diffusion_model.layers.1.attention.qkv.lora_A.weight": a,
        "diffusion_model.layers.1.attention.qkv.lora_B.weight": b,
    }
    n = h.apply_lora_weights(tf, state, strength=0.5)
    assert n == 1
    out = tf.layers[1].attention.qkv(x)
    expected = base_out + 0.5 * ((x @ a.T) @ b.T)
    assert torch.allclose(out, expected, atol=1e-5)
    # untouched layers keep working
    assert tf.layers[0].attention.qkv(x).shape == (3, 12)
    # a LoRA targeting nothing reports no layers
    assert h.apply_lora_weights(tf, {"diffusion_model.layers.9.attention.qkv.lora_A.weight": a,
                                     "diffusion_model.layers.9.attention.qkv.lora_B.weight": b}) == 0


def test_helper_apply_lora_weights_puts_buffers_on_the_layer_device():
    """The base layers live on the GPU: a CPU-resident LoRA buffer broke generation with
    'Expected all tensors to be on the same device, but got mat2 is on cpu'.  A meta-device layer
    catches a wrapper that stays on the default device."""
    torch = pytest.importorskip("torch")
    h = _load_helper()

    class T(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.layers[0].attention = torch.nn.Module()
            with torch.device("meta"):
                self.layers[0].attention.qkv = torch.nn.Linear(4, 12, bias=False)

    tf = T()
    state = {
        "diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.randn(2, 4),
        "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.randn(12, 2),
    }
    assert h.apply_lora_weights(tf, state, strength=0.5) == 1
    w = tf.layers[0].attention.qkv
    assert w.lora_a.device == torch.device("meta") and w.lora_b.device == torch.device("meta")


# -- image pipeline end-to-end (no GPU) -------------------------------------------------------------


def test_image_pipeline_runs_ideogram_outpaint(monkeypatch, tmp_path):
    from PIL import Image
    from aive.config import Settings
    from aive.core.image_pipeline import run_image_pipeline

    src = tmp_path / "in.png"
    Image.fromarray(np.full((240, 320, 3), 90, dtype=np.uint8)).save(src)
    out = tmp_path / "out.png"
    calls = {}

    def fake_frame(frame, tw, th, **kw):
        calls.update(shape=frame.shape, tw=tw, th=th)
        return np.full((th, tw, 3), 150, dtype=np.uint8)

    monkeypatch.setattr(io_, "ideogram_outpaint_frame", fake_frame)
    s = Settings(widescreen_enabled=True, widescreen_mode="ideogram_outpaint", widescreen_target_aspect="16:9",
                 image_output_format="png")
    cfg = PipelineConfig.from_settings(s)
    res = run_image_pipeline("t", src, out, cfg)
    assert out.is_file()
    assert res["elapsed_s"] >= 0
    with Image.open(out) as im:
        w, h = im.size
    assert (w, h) == (res["output_width"], res["output_height"])
    tw, th = WidescreenStage(cfg.widescreen_config()).output_dims(StageContext(320, 240, "1"))
    assert (w, h) == (tw, th)
    assert calls == {"shape": (240, 320, 3), "tw": tw, "th": th}
    arr = np.asarray(Image.open(out).convert("RGB"))
    assert tuple(int(v) for v in arr[h // 2, 2]) == (150, 150, 150)  # generated wing untouched


# -- UI ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_widescreen_ideogram_outpaint(qapp):
    from aive.config import Settings
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    modes = [page.ws_mode_combo.itemData(i) for i in range(page.ws_mode_combo.count())]
    assert "ideogram_outpaint" in modes and "ltx_outpaint" in modes
    # default mode: the outpaint controls are greyed out
    assert page.ws_mode_combo.currentData() == "anamorphic_smart"
    assert not page.ws_outpaint_prompt_edit.isEnabled() and not page.ws_outpaint_seed_spin.isEnabled()
    assert not page.ws_outpaint_res_combo.isEnabled() and not page.ws_outpaint_strength_spin.isEnabled()

    page.ws_mode_combo.setCurrentIndex(modes.index("ideogram_outpaint"))
    assert page.ws_outpaint_prompt_edit.isEnabled() and page.ws_outpaint_seed_spin.isEnabled()
    assert page.ws_outpaint_strength_spin.isEnabled() and not page.ws_outpaint_res_combo.isEnabled()

    page.ws_mode_combo.setCurrentIndex(modes.index("ltx_outpaint"))
    assert page.ws_outpaint_prompt_edit.isEnabled() and page.ws_outpaint_res_combo.isEnabled()
    assert not page.ws_outpaint_strength_spin.isEnabled()

    page.ws_mode_combo.setCurrentIndex(modes.index("ideogram_outpaint"))
    page.ws_outpaint_prompt_edit.setText("  the beach continues  ")
    page.ws_outpaint_strength_spin.setValue(1.0)
    page.ws_outpaint_seed_spin.setValue(99)
    d = page.collect()
    assert d["widescreen_mode"] == "ideogram_outpaint"
    assert d["widescreen_outpaint_prompt"] == "the beach continues"
    assert d["widescreen_outpaint_strength"] == 1.0 and d["widescreen_outpaint_seed"] == 99

    page.load(Settings(widescreen_enabled=True, widescreen_mode="ideogram_outpaint",
                       widescreen_outpaint_strength=0.0, widescreen_outpaint_prompt="more sea"))
    assert page.ws_mode_combo.currentData() == "ideogram_outpaint"
    assert page.ws_outpaint_strength_spin.value() == 0.0
    assert page.ws_outpaint_prompt_edit.text() == "more sea"
    assert page.ws_outpaint_strength_spin.isEnabled()
    page.deleteLater()
