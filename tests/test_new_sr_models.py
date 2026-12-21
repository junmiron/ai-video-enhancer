"""New SR model families: NERVE (x2/x4), DAT (x4 family), RealBasicVSR (clip x4)."""
from __future__ import annotations

import numpy as np
import torch

from aive.models.registry import get_model, load_manifest
from aive.stages.upscale.sr_model import (
    SR_MODELS,
    build_sr,
    load_sr_state_dict,
    spec_for,
    unwrap_sr_state,
)

NEW_MODELS = (
    "nerve_x2",
    "nerve_x4",
    "dat_x4",
    "dat_s_x4",
    "dat_2_x4",
    "dat_light_x4",
    "realbasicvsr_x4",
)


def test_new_models_registered_in_specs_and_manifest():
    manifest = load_manifest()
    for name in NEW_MODELS:
        assert name in SR_MODELS, name
        spec = spec_for(name)
        info = get_model(name, task="sr")
        assert info.name == name
        assert info.sha256 and len(info.sha256) == 64
        assert info.urls
        if name == "realbasicvsr_x4":
            assert info.kind == "clip"
            assert spec.scale == 4
        elif name == "nerve_x2":
            assert info.kind == "frame" and spec.scale == 2 and spec.max_scale == 2
        elif name == "nerve_x4":
            assert info.kind == "frame" and spec.scale == 4
        else:
            assert info.kind == "frame" and spec.scale == 4
            # DAT's window attention needs dims divisible by the split size
            assert spec.pad_mod in (16, 32)
        assert manifest[name].task == "sr"


def test_dat_variants_need_fp32_when_they_overflow():
    # DAT and DAT-2 overflow to NaN in fp16 on real weights -> run fp32 end to end.
    assert spec_for("dat_x4").fp32 is True
    assert spec_for("dat_2_x4").fp32 is True
    assert spec_for("dat_s_x4").fp32 is False
    assert spec_for("dat_light_x4").fp32 is False
    assert spec_for("nerve_x2").fp32 is False


def test_nerve_forward_shapes():
    for name, scale in (("nerve_x2", 2), ("nerve_x4", 4)):
        model = build_sr(name, device="cpu").eval()
        x = torch.rand(1, 3, 16, 24)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 3, 16 * scale, 24 * scale)
        # bicubic base residual keeps the output close to the input's value range
        assert torch.isfinite(y).all()


def test_dat_light_forward_shape_cpu():
    model = build_sr("dat_light_x4", device="cpu").eval()
    x = torch.rand(1, 3, 32, 32)  # H % 8 == 0, W % 32 == 0
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 128, 128)
    assert torch.isfinite(y).all()


def test_realbasicvsr_forward_shape_cpu():
    model = build_sr("realbasicvsr_x4", device="cpu").eval()
    x = torch.rand(1, 2, 3, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 2, 3, 256, 256)
    assert torch.isfinite(y).all()


def test_unwrap_prefers_generator_ema_weights():
    state = {
        "generator_ema.conv.weight": torch.ones(1),
        "generator.conv.weight": torch.zeros(1),
        "discriminator.conv.weight": torch.zeros(1),
    }
    out = unwrap_sr_state(state)
    assert list(out) == ["conv.weight"]
    assert float(out["conv.weight"]) == 1.0


def test_unwrap_state_dict_container_with_ema_prefix():
    state = {
        "meta": {},
        "state_dict": {
            "generator_ema.image_cleaning.0.main.0.weight": torch.ones(1),
            "generator.image_cleaning.0.main.0.weight": torch.zeros(1),
        },
    }
    out = unwrap_sr_state(state)
    assert list(out) == ["image_cleaning.0.main.0.weight"]


def test_load_sr_state_dict_reads_safetensors(tmp_path):
    from safetensors.torch import save_file

    p = tmp_path / "m.safetensors"
    save_file({"stem.weight": torch.ones(1)}, str(p))
    state = load_sr_state_dict(p)
    assert float(state["stem.weight"]) == 1.0


def test_new_models_present_in_manifest_names():
    names = {m["name"] for m in __import__("json").loads(
        open("assets/models/manifest.json", encoding="utf-8").read())["models"]}
    assert set(NEW_MODELS) <= names
