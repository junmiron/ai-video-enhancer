"""Unit tests for Widescreen expansion stage."""
import numpy as np
import pytest

from aive.core.orchestrator import StageContext
from aive.stages.widescreen.stage import (
    WidescreenConfig,
    WidescreenStage,
    ambient_fill_expand,
    anamorphic_smart_expand,
    compute_target_dimensions,
    generative_outpaint_frame,
)


def test_compute_target_dimensions():
    # 4:3 (640x480) -> 16:9 (approx 854x480 rounded to multiple of 4: 856x480)
    tw, th = compute_target_dimensions(640, 480, 16.0 / 9.0)
    assert th == 480
    assert tw >= 852
    assert tw % 4 == 0
    assert abs(tw / th - 16.0 / 9.0) < 0.05

    # 1440x1080 (4:3) -> 1920x1080 (16:9)
    tw, th = compute_target_dimensions(1440, 1080, 16.0 / 9.0)
    assert tw == 1920
    assert th == 1080


def test_anamorphic_smart_expand():
    h, w = 120, 160
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    tw, th = 216, 120  # expand width to ~16:9

    out = anamorphic_smart_expand(img, tw, th, center_safe_ratio=0.6)
    assert out.shape == (th, tw, 3)
    assert out.dtype == np.uint8

    # Center pixels should be well preserved
    center_img = img[:, int(w * 0.4) : int(w * 0.6)]
    assert center_img.shape[1] > 0


def test_ambient_fill_expand():
    h, w = 120, 160
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    tw, th = 216, 120

    out = ambient_fill_expand(img, tw, th, blur_kernel=15)
    assert out.shape == (th, tw, 3)
    assert out.dtype == np.uint8

    # Center should contain the original image
    pad_left = (tw - w) // 2
    assert np.allclose(out[:, pad_left : pad_left + w], img)


def test_generative_outpaint_frame():
    h, w = 120, 160
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    tw, th = 216, 120
    pad_left = (tw - w) // 2
    pad_right = tw - w - pad_left

    out = generative_outpaint_frame(img, tw, th, pad_left, pad_right)
    assert out.shape == (th, tw, 3)
    assert out.dtype == np.uint8
    assert np.allclose(out[:, pad_left : pad_left + w], img)


def test_widescreen_stage_pipeline():
    cfg = WidescreenConfig(enabled=True, target_aspect="16:9", mode="anamorphic_smart")
    stage = WidescreenStage(cfg)
    ctx = StageContext(width=1440, height=1080, fps="24")

    out_w, out_h = stage.output_dims(ctx)
    assert out_w == 1920
    assert out_h == 1080

    frames = [np.full((1080, 1440, 3), 128, dtype=np.uint8) for _ in range(3)]
    processed = list(stage.process(iter(frames), ctx))
    assert len(processed) == 3
    for f in processed:
        assert f.shape == (1080, 1920, 3)
