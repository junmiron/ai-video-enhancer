"""Unit tests for 2D to 3D Stereoscopic Conversion Engine (DIBR)."""
import numpy as np
import pytest

from aive.stages.depth.stereo3d import (
    Stereo3DConfig,
    render_anaglyph,
    render_over_under,
    render_side_by_side,
    render_stereo_frame,
    synthesize_stereo_pair,
    warp_dibr_view,
)


def test_warp_dibr_view_shapes():
    h, w = 120, 160
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    depth = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w).repeat(h, axis=0)

    # Warp left and right views
    left = warp_dibr_view(img, depth, shift_multiplier=-0.5, separation=0.03, convergence=0.5)
    right = warp_dibr_view(img, depth, shift_multiplier=0.5, separation=0.03, convergence=0.5)

    assert left.shape == (h, w, 3)
    assert right.shape == (h, w, 3)
    assert left.dtype == np.uint8
    assert right.dtype == np.uint8


def test_synthesize_stereo_pair():
    h, w = 100, 140
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    depth = np.full((h, w), 0.5, dtype=np.float32)

    left, right = synthesize_stereo_pair(img, depth, separation=0.02, convergence=0.5)
    assert left.shape == (h, w, 3)
    assert right.shape == (h, w, 3)
    # At convergence depth 0.5, disparity should be 0, so images match closely
    assert np.allclose(left, img, atol=2)
    assert np.allclose(right, img, atol=2)


def test_render_formats():
    h, w = 100, 140
    left = np.full((h, w, 3), 100, dtype=np.uint8)
    right = np.full((h, w, 3), 200, dtype=np.uint8)

    # Half SBS -> W x H
    sbs_half = render_side_by_side(left, right, half=True)
    assert sbs_half.shape == (h, w, 3)

    # Full SBS -> 2W x H
    sbs_full = render_side_by_side(left, right, half=False)
    assert sbs_full.shape == (h, 2 * w, 3)

    # Half OU -> W x H
    ou_half = render_over_under(left, right, half=True)
    assert ou_half.shape == (h, w, 3)

    # Full OU -> W x 2H
    ou_full = render_over_under(left, right, half=False)
    assert ou_full.shape == (2 * h, w, 3)

    # Anaglyph Red-Cyan -> W x H
    anaglyph = render_anaglyph(left, right, mode="dubois")
    assert anaglyph.shape == (h, w, 3)
    assert anaglyph.dtype == np.uint8


def test_render_stereo_frame_pipeline():
    h, w = 80, 100
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    depth = np.random.rand(h, w).astype(np.float32)

    cfg_sbs = Stereo3DConfig(enabled=True, format="half_sbs", separation=0.03, convergence=0.5)
    out_sbs = render_stereo_frame(img, depth, cfg_sbs)
    assert out_sbs.shape == (h, w, 3)

    cfg_anaglyph = Stereo3DConfig(enabled=True, format="anaglyph_red_cyan")
    out_ana = render_stereo_frame(img, depth, cfg_anaglyph)
    assert out_ana.shape == (h, w, 3)


def test_anaglyph_rgb_channel_order():
    """Half-colour anaglyph: R = luma(left), G/B = right (RGB contract)."""
    h, w = 8, 8
    left = np.zeros((h, w, 3), dtype=np.uint8)
    right = np.zeros((h, w, 3), dtype=np.uint8)
    left[..., 0] = 200   # red-only, left eye (RGB)
    right[..., 2] = 180  # blue-only, right eye (RGB)

    out = render_anaglyph(left, right, mode="half_color")
    assert out[..., 0].mean() == pytest.approx(0.299 * 200, abs=2.0)  # red = luma(left)
    assert out[..., 1].mean() == 0
    assert out[..., 2].mean() == pytest.approx(180.0, abs=1.0)        # blue = right.B


def test_depth_pass_stereo_bgr_boundary_keeps_red_in_red():
    """Pipeline frames are BGR; anaglyph must not swap red and blue."""
    from aive.stages.depth.depth_pass import render_stereo_bgr

    h, w = 16, 16
    frame_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    frame_bgr[..., 2] = 200  # pure red in BGR (channel 2)
    depth = np.full((h, w), 0.5, dtype=np.float32)  # at the convergence plane -> no disparity
    cfg = Stereo3DConfig(
        enabled=True, format="anaglyph_red_cyan", anaglyph_mode="half_color",
        separation=0.0, convergence=0.5,
    )

    out_bgr = render_stereo_bgr(frame_bgr, depth, cfg)
    assert out_bgr.shape == (h, w, 3)
    # Half-colour anaglyph: R = luma(left) = 0.299*200 ~ 60; right view has no G/B.
    assert out_bgr[..., 2].mean() == pytest.approx(0.299 * 200, abs=3.0), "red channel must carry luma(left)"
    assert out_bgr[..., 0].mean() < 3.0, "blue channel must come from the (blue-less) right view"
    assert out_bgr[..., 1].mean() < 3.0
