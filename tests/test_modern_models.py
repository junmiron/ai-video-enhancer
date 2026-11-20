"""Unit tests for modern Transformer & Diffusion Super-Resolution and Frame-Interpolation models."""
import numpy as np
import pytest
import torch

from aive.stages.interpolate.ema_vfi_model import EMAVFINet, EMAVFIRunner
from aive.stages.interpolate.stage import build_fi_runner
from aive.stages.upscale._hat_arch import HAT
from aive.stages.upscale._swinir_arch import SwinIR
from aive.stages.upscale.sr_model import build_sr, spec_for


def test_hat_architecture_forward():
    # Test lightweight forward on CPU
    model = HAT(in_chans=3, num_feat=16, depths=(2, 2), num_heads=(2, 2), window_size=8, upscale=4)
    model.eval()

    # Input: [B=1, C=3, H=32, W=32]
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)

    # 4x upscale -> 128x128
    assert out.shape == (1, 3, 128, 128)


def test_swinir_architecture_forward():
    model = SwinIR(in_chans=3, num_feat=16, depths=(2, 2), num_heads=(2, 2), window_size=8, upscale=4)
    model.eval()

    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)

    # 4x upscale -> 128x128
    assert out.shape == (1, 3, 128, 128)


def test_sr_model_registry_specs():
    spec_hat = spec_for("hat_x4")
    assert spec_hat.name == "hat_x4"
    assert spec_hat.scale == 4
    assert spec_hat.pad_mod == 16

    spec_swin = spec_for("swinir_x4")
    assert spec_swin.name == "swinir_x4"
    assert spec_swin.scale == 4
    assert spec_swin.pad_mod == 8


def test_ema_vfi_model_forward():
    net = EMAVFINet(in_ch=3, feat_dim=16)
    net.eval()

    img0 = torch.rand(1, 3, 32, 32)
    img1 = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        out = net(img0, img1, t=0.5)

    assert out.shape == (1, 3, 32, 32)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_ema_vfi_runner_contract():
    h, w = 64, 64
    runner = EMAVFIRunner(weights_path="", width=w, height=h, device="cpu")
    f0 = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    f1 = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    interp = runner(f0, f1, t=0.5)
    assert interp.shape == (h, w, 3)
    assert interp.dtype == np.uint8

    runner.unload()
    assert runner.model is None


def test_build_fi_runner_ema_vfi():
    runner = build_fi_runner("ema_vfi", "", 64, 64)
    assert isinstance(runner, EMAVFIRunner)
    runner.unload()
