import numpy as np
import pytest
import torch

from aive.stages.upscale.sr_model import SR_MODELS, build_sr, spec_for


def test_video_restoration_models_registered():
    assert "vrt_x4" in SR_MODELS
    assert "rvrt_x4" in SR_MODELS
    assert "basicvsr_pp_x4" in SR_MODELS

    assert spec_for("vrt_x4").scale == 4
    assert spec_for("rvrt_x4").scale == 4
    assert spec_for("basicvsr_pp_x4").scale == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU restoration models")
def test_vrt_gpu_forward():
    from aive.stages.upscale._vrt_arch import VRT

    depths = [2] * 7 + [1] * 6
    embed_dims = [120] * 7 + [180] * 6
    num_heads = [6] * 13
    model = VRT(
        upscale=4,
        img_size=[2, 64, 64],
        window_size=[2, 8, 8],
        depths=depths,
        embed_dims=embed_dims,
        num_heads=num_heads,
        pa_frames=2,
        deformable_groups=12,
        indep_reconsts=[11, 12],
    ).cuda().eval()

    x = torch.randn(1, 2, 3, 64, 64, device="cuda")
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 2, 3, 256, 256)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU restoration models")
def test_rvrt_gpu_forward():
    from aive.stages.upscale._rvrt_arch import RVRT

    model = RVRT(
        upscale=4,
        clip_size=2,
        img_size=[2, 64, 64],
        window_size=[2, 8, 8],
        num_blocks=[1, 1, 1],
        depths=[1, 1, 1],
        embed_dims=[144, 144, 144],
        num_heads=[6, 6, 6],
        deformable_groups=12,
        attention_heads=12,
    ).cuda().eval()

    x = torch.randn(1, 2, 3, 64, 64, device="cuda")
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 2, 3, 256, 256)

    # Test odd sequence lengths (e.g. 1 frame, 3 frames, 33 frames as in scene segment splits)
    for t in (1, 3, 33):
        x_odd = torch.randn(1, t, 3, 64, 64, device="cuda")
        with torch.no_grad():
            y_odd = model(x_odd)
        assert y_odd.shape == (1, t, 3, 256, 256)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU restoration models")
def test_basicvsr_pp_gpu_forward():
    from aive.stages.upscale._basicvsr_pp_arch import BasicVSRPlusPlus

    model = BasicVSRPlusPlus(mid_channels=32, num_blocks=2).cuda().eval()
    x = torch.randn(1, 3, 3, 64, 64, device="cuda")
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 3, 3, 256, 256)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for windowed clip SR")
def test_windowed_clip_sr_pads_and_streams(monkeypatch):
    """Sliding-window clip SR (RVRT path): odd dims padded to the spec's pad_mod /
    min_dim, frames streamed through windows, exact native output size, no seams."""
    import types

    import aive.models.downloader as dl
    import aive.models.registry as reg
    import aive.stages.upscale.stage as st_mod
    from aive.stages.upscale.stage import UpscaleConfig, UpscaleStage

    class _Up4(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):  # (1,T,3,H,W) -> nearest 4x
            b, t, c, h, w = x.shape
            y = torch.nn.functional.interpolate(
                x.reshape(b * t, c, h, w), scale_factor=4, mode="nearest"
            )
            return y.reshape(b, t, c, h * 4, w * 4)

    monkeypatch.setattr(st_mod, "load_sr", lambda name, weights, **kw: _Up4().eval())
    monkeypatch.setattr(dl, "download_model", lambda info: "fake.pth")
    monkeypatch.setattr(reg, "get_model", lambda name, task=None: types.SimpleNamespace(name=name, kind="clip"))

    stage = UpscaleStage(UpscaleConfig(enabled=True, model="rvrt_x4"))  # native x4
    frames = [np.full((70, 50, 3), (i * 10) % 256, dtype=np.uint8) for i in range(20)]
    ctx = types.SimpleNamespace(width=50, height=70, control=None)

    out = list(stage.process(iter(frames), ctx))
    assert len(out) == 20
    assert all(o.shape == (280, 200, 3) and o.dtype == np.uint8 for o in out)
    # nearest-upscale of constant frames + blending identical values is exact per frame
    assert [int(o[0, 0, 0]) for o in out] == [int(f[0, 0, 0]) for f in frames]
    # the windowed model is cached on the stage and released by unload()
    assert "rvrt_x4" in stage._video_restore_models
    stage.unload()
    assert stage._video_restore_models == {}
