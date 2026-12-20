"""Unit tests for modern Transformer & Diffusion Super-Resolution and Frame-Interpolation models."""
import numpy as np
import pytest
import torch

from aive.stages.interpolate.ema_vfi_model import EMAVFINet, EMAVFIRunner
from aive.stages.interpolate.film_model import FILMRunner, estimate_vram_bytes
from aive.stages.interpolate.stage import build_fi_runner
from aive.stages.upscale._hat_arch import HAT
from aive.stages.upscale._swinir_arch import SwinIR
from aive.stages.upscale.sr_model import build_sr, spec_for


def test_hat_architecture_forward():
    # Test forward using build_sr
    model = build_sr("hat_x4", device="cpu")
    model.eval()

    # Input: [B=1, C=3, H=32, W=32]
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)

    # 4x upscale -> 128x128
    assert out.shape == (1, 3, 128, 128)


def test_swinir_architecture_forward():
    model = build_sr("swinir_x4", device="cpu")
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


def _stub_film_checkpoint(monkeypatch, tmp_path):
    """Write a dummy checkpoint file and make torch.jit.load return a deterministic
    stand-in with the same forward contract (linear blend between x0 and x1)."""
    import aive.stages.interpolate.film_model as fm

    class _StubFilm(torch.nn.Module):
        def forward(self, x0, x1, dt):
            return x0 * (1 - dt) + x1 * dt

    ckpt = tmp_path / "film_net_fp16.pt"
    ckpt.write_bytes(b"stub-checkpoint")
    monkeypatch.setattr(fm.torch.jit, "load", lambda path, map_location=None: _StubFilm())
    return ckpt


def test_film_runner_requires_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        FILMRunner(weights_path=tmp_path / "missing.pt", width=64, height=64, device="cpu")
    with pytest.raises(FileNotFoundError):
        FILMRunner(weights_path="", width=64, height=64, device="cpu")


def test_film_runner_rejects_foreign_checkpoint(tmp_path):
    import aive.stages.interpolate.film_model as fm

    bad = tmp_path / "not_film.pt"
    bad.write_bytes(b"not a torchscript module")
    # The real loader must raise a clear error, not fall back to a random-weight net.
    with pytest.raises(RuntimeError, match="TorchScript"):
        FILMRunner(weights_path=bad, width=64, height=64, device="cpu")


def test_film_runner_contract_and_padding(monkeypatch, tmp_path):
    ckpt = _stub_film_checkpoint(monkeypatch, tmp_path)
    h, w = 30, 50  # not multiples of 64 -> padded internally, cropped back
    runner = FILMRunner(weights_path=ckpt, width=w, height=h, device="cpu")
    assert (runner.pw, runner.ph) == (64, 64)
    assert runner.dtype == torch.float32

    f0 = np.full((h, w, 3), 40, dtype=np.uint8)
    f1 = np.full((h, w, 3), 200, dtype=np.uint8)

    half = runner(f0, f1, t=0.5)
    assert half.shape == (h, w, 3) and half.dtype == np.uint8
    # stub = linear blend; BGR->RGB->BGR round trip is the identity
    assert np.abs(half.astype(int) - 120).max() <= 1
    assert np.abs(runner(f0, f1, t=0.0).astype(int) - 40).max() <= 1
    assert np.abs(runner(f0, f1, t=1.0).astype(int) - 200).max() <= 1

    runner.unload()
    assert runner.jit_model is None
    with pytest.raises(RuntimeError, match="unloaded"):
        runner(f0, f1, t=0.5)


def test_film_tiled_matches_full_frame(monkeypatch, tmp_path):
    """Tiling (multiple 64-aligned tiles with 64 px overlap) must reproduce the
    full-frame result when the model is pixel-wise: the feather blend is a
    partition of unity."""
    ckpt = _stub_film_checkpoint(monkeypatch, tmp_path)
    h, w = 200, 160
    runner = FILMRunner(weights_path=ckpt, width=w, height=h, device="cpu")

    rng = np.random.default_rng(3)
    f0 = rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8)
    f1 = rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8)

    full = runner(f0, f1, t=0.37).astype(np.int16)

    runner._tile_cover = 128  # force tiling (5 tiles over 200x160: 3 rows x 2 cols)
    tiled = runner(f0, f1, t=0.37).astype(np.int16)

    assert tiled.shape == (h, w, 3)
    assert np.abs(tiled - full).max() <= 1, f"tile seam: max diff {np.abs(tiled - full).max()}"
    runner.unload()


def test_film_tile_cover_respects_vram_budget(monkeypatch, tmp_path):
    """On a busy/limited GPU the tile cover is 64-aligned and fits the budget."""
    ckpt = _stub_film_checkpoint(monkeypatch, tmp_path)
    runner = FILMRunner(weights_path=ckpt, width=3840, height=2160, device="cpu")

    free = 2 * 2**30  # 2 GiB free -> full 4K frame (11.3 GiB, ~1.46 KB/px) cannot fit
    assert estimate_vram_bytes(2160, 3840) > runner._budget(free)

    cover = runner._choose_tile_cover(free)
    assert cover % 64 == 0 and cover >= 128 and cover < 3840
    tile_side = min(cover + 2 * 64, 3840)
    assert estimate_vram_bytes(tile_side, tile_side) <= runner._budget(free)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the FILM GPU path")
def test_film_runner_gpu_fp16_and_real_checkpoint():
    """Real TorchScript checkpoint on GPU: fp16, exact-size uint8 output, fits comfortably."""
    from aive.config import model_cache_dir
    from aive.models.registry import get_model

    info = get_model("film", task="fi")
    ckpt_dir = model_cache_dir() / info.name / info.version
    ckpts = list(ckpt_dir.glob("film_net_*.pt")) if ckpt_dir.is_dir() else []
    if not ckpts:
        pytest.skip("FILM checkpoint not in local cache")

    h, w = 96, 128
    runner = FILMRunner(weights_path=ckpts[0], width=w, height=h)
    assert runner.dtype == torch.float16, "GPU path must run fp16 (11.3 GiB at 4K vs 22.6 GiB fp32)"

    rng = np.random.default_rng(0)
    f0 = rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8)
    f1 = rng.integers(0, 256, size=(h, w, 3)).astype(np.uint8)
    out = runner(f0, f1, t=0.5)
    assert out.shape == (h, w, 3) and out.dtype == np.uint8
    torch.cuda.synchronize()
    runner.unload()

    # 4K estimate documents the 32 GB fit (fp16 ~ 11.3 GiB measured).
    assert estimate_vram_bytes(2160, 3840) < 13 * 2**30


def test_build_fi_runner_film(monkeypatch, tmp_path):
    ckpt = _stub_film_checkpoint(monkeypatch, tmp_path)
    runner = build_fi_runner("film", ckpt, 64, 64)
    assert isinstance(runner, FILMRunner)
    runner.unload()
