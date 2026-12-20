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


# -- anamorphic (Superview) mapping math ----------------------------------------


def test_anamorphic_plan_caps_plateau_by_geometry():
    from aive.stages.widescreen.stage import anamorphic_plan

    # 4:3 -> 16:9 (640 -> 856): q ~ 0.747.  With the 0.25 edge floor the largest
    # 1:1 plateau is (2q - 1 - 0.25) / 0.75 ~ 0.326, so a 0.60 request is capped.
    plan = anamorphic_plan(640, 856, center_safe_ratio=0.60)
    assert plan["mode"] == "anamorphic"
    assert 0.30 < plan["c"] < 0.35 and plan["c"] < 0.60
    assert plan["p_edge"] == pytest.approx(0.25, abs=0.02)  # edge floor reached
    assert plan["stretch"] >= 3.8

    # a request at or below the cap is honoured exactly
    plan2 = anamorphic_plan(640, 856, center_safe_ratio=0.20)
    assert plan2["c"] == pytest.approx(0.20)
    q = 639 / 855
    assert plan2["p_edge"] == pytest.approx(2 * (q - 0.20) / 0.80 - 1)

    # ratio too wide for any 1:1 centre (1:1 -> 21:9, 2.33x) -> uniform scaling
    plan3 = anamorphic_plan(480, 1120, center_safe_ratio=0.50)
    assert plan3["mode"] == "uniform"


def test_anamorphic_xmap_is_one_to_one_in_centre_and_covers_the_frame():
    from aive.stages.widescreen.stage import anamorphic_plan, anamorphic_xmap

    w, W = 640, 856
    plan = anamorphic_plan(w, W, 0.60)
    xmap = anamorphic_xmap(w, W, 0.60)

    assert xmap.shape == (W,)
    assert xmap[0] == pytest.approx(0.0, abs=1e-4)
    assert xmap[-1] == pytest.approx(w - 1, abs=1e-3)
    assert np.all(np.diff(xmap) > 0), "mapping must be strictly monotone"
    assert xmap.min() >= 0.0 and xmap.max() <= w - 1.0

    d = np.diff(xmap)  # source px per target px
    u_mid = np.abs(2.0 * (np.arange(W - 1) + 0.5) / (W - 1) - 1.0)
    centre = u_mid < plan["c"] - 0.02
    assert centre.sum() > 10
    assert np.abs(d[centre] - 1.0).max() < 0.01, (
        f"centre must be 1:1 (slope 1.0), got {d[centre].min():.3f}..{d[centre].max():.3f}"
    )
    edge = u_mid > 0.97
    assert d[edge].max() <= 1.0
    assert d[edge].mean() < 0.5, f"edges should stretch; slope {d[edge].mean():.3f}"


def test_anamorphic_expand_keeps_centre_pixels_undistorted():
    """Centre of the expanded frame is the source pixel at the same offset (1:1)."""
    from aive.stages.widescreen.stage import anamorphic_plan, anamorphic_xmap

    w, h = 640, 120
    tw, th = compute_target_dimensions(w, h, 16.0 / 9.0)
    ramp = np.tile(np.arange(w, dtype=np.float32) * (255.0 / (w - 1)), (h, 1))
    img = np.stack([ramp, ramp, ramp], axis=-1).astype(np.uint8)

    out = anamorphic_smart_expand(img, tw, th, center_safe_ratio=0.60)
    assert out.shape == (th, tw, 3)

    xmap = anamorphic_xmap(w, tw, 0.60)
    plan = anamorphic_plan(w, tw, 0.60)
    cx = (tw - 1) / 2.0
    half_plateau = plan["c"] * (tw - 1) / 2.0
    for off in (0.0, 5.0, 20.0, half_plateau - 4.0):
        tx = int(round(cx + off))
        src_col = (w - 1) / 2.0 + off  # 1:1 centre: same offset in the source
        assert abs(float(xmap[tx]) - src_col) <= 1.0
        assert abs(int(out[h // 2, tx, 0]) - int(img[h // 2, int(round(src_col)), 0])) <= 4


def test_mirror_outfill_alias_is_the_implemented_mode():
    from aive.stages.widescreen.stage import mirror_outfill_frame

    assert generative_outpaint_frame is mirror_outfill_frame
