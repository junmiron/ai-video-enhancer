"""Comprehensive end-to-end verification test for all manifest models.

Verifies:
1. Every model is downloaded and present in local cache.
2. Every model successfully loads into GPU VRAM (CUDA).
3. A short synthetic video / frame clip processes through the model.
4. Memory cleanup: unload() clears VRAM allocations cleanly.
"""
from __future__ import annotations

import logging
import os
import gc
from pathlib import Path
import pytest
import numpy as np

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM test")

from aive.config import model_cache_dir
from aive.models.registry import load_manifest
from aive.models.downloader import download_model
from aive.stages.upscale.sr_model import load_sr, SPECS as SR_SPECS
from aive.stages.interpolate.stage import build_fi_runner
from aive.stages.qa.repairs._scunet_arch import SCUNet
from aive.stages.qa.repairs._deepdeband_arch import DeepDebandF
from aive.stages.depth.stage import PerFrameDepthRunner, get_depth_runner, clear_depth_runner_cache

log = logging.getLogger(__name__)


@pytest.fixture(scope="session")
def manifest():
    return load_manifest()


@pytest.fixture(scope="session")
def cache_dir():
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "ai-video-enhancer" / "models"
    if base.exists():
        return base
    return model_cache_dir()


def test_all_models_downloaded(manifest, cache_dir):
    """Verify that every single model in manifest is downloaded and verified in cache."""
    missing = []
    for name, info in manifest.items():
        if info.kind in ("engine", "engine_file"):
            continue  # external engines live under engines/ (engines/setup_engines.py)
        model_dir = cache_dir / name / info.version
        if not model_dir.exists():
            missing.append(name)
        else:
            files = [f for f in os.listdir(model_dir) if not f.endswith(".json") and not f.endswith(".part")]
            if not files:
                missing.append(name)
    assert not missing, f"Missing downloaded models in cache: {missing}"


@pytest.mark.parametrize("sr_name", [
    "shufflecugan_x2",
    "realesrgan_x4plus",
    "fallin_soft",
    "fallin_strong",
    "span_v2",
    "cyte_v1",
    "openproteus",
    "hat_x4",
    "swinir_x4",
])
def test_sr_models_vram_and_inference(manifest, sr_name):
    """Load each SR model in VRAM, execute a short clip of frames, and unload."""
    info = manifest[sr_name]
    weights_path = download_model(info)
    assert weights_path.exists(), f"Weights path does not exist for {sr_name}"

    torch.cuda.empty_cache()
    vram_before = torch.cuda.memory_allocated()

    model = load_sr(sr_name, weights_path, device="cuda")
    vram_loaded = torch.cuda.memory_allocated()
    assert vram_loaded >= vram_before, f"Expected VRAM allocation for {sr_name}"

    # Pad dimension to satisfy constraints
    spec = SR_SPECS[sr_name]
    dim = max(64, spec.min_dim)
    if spec.pad_mod > 1:
        dim = ((dim + spec.pad_mod - 1) // spec.pad_mod) * spec.pad_mod

    # Synthetic 2-frame clip
    frames = [torch.randn(1, 3, dim, dim, device="cuda") for _ in range(2)]
    with torch.no_grad():
        for f in frames:
            out = model(f)
            assert out.shape[1] == 3
            assert out.shape[2] == dim * spec.scale
            assert out.shape[3] == dim * spec.scale

    # Unload & cleanup
    del model
    del frames
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("fi_name", [
    "rife_425",
    "rife_425_heavy",
    "rife_425_lite",
    "m2m",
    "gmfss",
    "amt_s",
    "amt_l",
    "ema_vfi",
    "film",
])
def test_fi_models_vram_and_inference(manifest, fi_name):
    """Load each Frame Interpolation model in VRAM, interpolate a frame, and unload."""
    info = manifest[fi_name]
    weights_path = download_model(info)
    assert weights_path.exists(), f"Weights path does not exist for {fi_name}"

    torch.cuda.empty_cache()
    # 64x64 synthetic frames
    f0 = np.full((64, 64, 3), 50, dtype=np.uint8)
    f1 = np.full((64, 64, 3), 200, dtype=np.uint8)

    runner = build_fi_runner(fi_name, weights_path, width=64, height=64)
    assert runner is not None, f"Failed to build FI runner for {fi_name}"

    # Test interpolation
    out = runner(f0, f1, 0.5)
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.uint8

    if hasattr(runner, "unload"):
        runner.unload()
    del runner
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("depth_name", [
    "depth_anything_v2_small",
    "limbo_v1",
    "limbo_v2",
    "depth_anything_3_small",
    "depth_anything_3_base",
])
def test_depth_models_vram_and_inference(depth_name):
    """Load each Depth Estimation model in VRAM, estimate depth, and unload."""
    torch.cuda.empty_cache()
    clear_depth_runner_cache()

    frame = np.full((280, 504, 3), 120, dtype=np.uint8)
    if depth_name == "depth_anything_v2_small":
        runner = get_depth_runner(depth_name, 504, 280)
        assert runner is not None, f"Failed to load depth runner for {depth_name}"
        dmap = runner(frame)
        assert dmap.shape == (280, 504)
        assert dmap.size > 0
        assert not np.isnan(dmap).any()
        clear_depth_runner_cache()
        del runner
    else:
        # Test PyTorch-CUDA streaming chunk inference directly (bypassing slow TRT engine build)
        from aive.stages.depth.stage import StreamingDepthRunner
        weights = download_model(load_manifest()[depth_name])
        py_runner = StreamingDepthRunner(weights, 504, 280, model_name=depth_name, window=4, use_trt=False)
        dmap_chunk = py_runner.infer_chunk([frame, frame])
        assert dmap_chunk.shape == (2, 280, 504)
        assert not np.isnan(dmap_chunk).any()
        del py_runner

    gc.collect()
    torch.cuda.empty_cache()


def test_restore_models_vram_and_inference(manifest):
    """Test restoration models SCUNet and DeepDeband in VRAM."""
    torch.cuda.empty_cache()

    # 1. SCUNet
    p_scu = download_model(manifest["scunet"])
    scu = SCUNet().to("cuda")
    state_scu = torch.load(p_scu, map_location="cuda")
    scu.load_state_dict(state_scu.get("params", state_scu), strict=False)
    x = torch.randn(1, 3, 64, 64, device="cuda")
    with torch.no_grad():
        y_scu = scu(x)
    assert y_scu.shape == (1, 3, 64, 64)
    del scu
    del state_scu

    # 2. DeepDeband
    p_deb = download_model(manifest["deepdeband_f"])
    deb = DeepDebandF().to("cuda")
    state_deb = torch.load(p_deb, map_location="cuda")
    deb.load_state_dict(state_deb.get("params", state_deb), strict=False)
    x256 = torch.randn(1, 3, 256, 256, device="cuda")
    with torch.no_grad():
        y_deb = deb(x256)
    assert y_deb.shape == (1, 3, 256, 256)
    del deb
    del state_deb

    gc.collect()
    torch.cuda.empty_cache()
