"""2D-to-3D Stereoscopic Conversion Engine via Depth-Image-Based Rendering (DIBR).

Transforms 2D RGB frames and monocular depth maps (e.g. from Depth Anything V3 /
Limbo) into stereoscopic 3D video.

Supported 3D Stereoscopic Formats:
* **half_sbs**: Half Side-by-Side (3D TVs, VR headsets, Skybox, Virtual Desktop).
* **full_sbs**: Full Side-by-Side (2W x H full-fidelity stereoscopic pair).
* **anaglyph_red_cyan**: Universal Red-Cyan 3D (Dubois least-squares matrix),
  playable on any standard 2D monitor/screen with standard 3D glasses.
* **half_ou**: Half Over-Under (Top-Bottom).
* **full_ou**: Full Over-Under (W x 2H).

Mathematical Formulation:
    Horizontal disparity dx(x, y) = separation * (depth(x, y) - convergence) * width
    Left Eye:  x_left  = x - dx / 2
    Right Eye: x_right = x + dx / 2
Disocclusions (unseen background revealed by shifted foreground) are inpainted
via directional edge filling or Fast Marching Telea inpainting.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Dubois least-squares photometric matrices for high-fidelity Red-Cyan Anaglyph
DUBOIS_LEFT = np.array(
    [
        [0.456100, 0.500484, 0.176381],
        [-0.040082, -0.037824, -0.015757],
        [-0.015216, -0.020597, -0.005468],
    ],
    dtype=np.float32,
)

DUBOIS_RIGHT = np.array(
    [
        [-0.043471, -0.087939, -0.001555],
        [0.378476, 0.733640, -0.018450],
        [-0.072152, -0.112961, 1.226400],
    ],
    dtype=np.float32,
)

# Half-color anaglyph matrix (preserves more perceptual brightness)
HALF_COLOR_LEFT = np.array(
    [
        [0.299, 0.587, 0.114],
        [0.000, 0.000, 0.000],
        [0.000, 0.000, 0.000],
    ],
    dtype=np.float32,
)

HALF_COLOR_RIGHT = np.array(
    [
        [0.000, 0.000, 0.000],
        [0.000, 1.000, 0.000],
        [0.000, 0.000, 1.000],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class Stereo3DConfig:
    """Configuration for 2D to 3D stereoscopic rendering."""

    enabled: bool = False
    format: str = "half_sbs"  # half_sbs | full_sbs | anaglyph_red_cyan | half_ou | full_ou
    separation: float = 0.02  # interocular distance / depth strength (fraction of width, e.g. 0.02 = 2%)
    convergence: float = 0.5  # zero-disparity plane in [0, 1] (objects > conv pop out, < conv recede)
    inpaint_method: str = "fast"  # fast | telea | edge_fill
    anaglyph_mode: str = "dubois"  # dubois | half_color


def warp_dibr_view(
    image: np.ndarray,
    depth: np.ndarray,
    shift_multiplier: float,
    separation: float,
    convergence: float,
    inpaint_method: str = "fast",
) -> np.ndarray:
    """Warp an RGB frame horizontally according to depth and parallax shift.

    Parameters
    ----------
    image : np.ndarray
        uint8 [H, W, 3] BGR or RGB image.
    depth : np.ndarray
        float32 [H, W] in [0.0, 1.0], where 1.0 is near / foreground, 0.0 is far / background.
    shift_multiplier : float
        -0.5 for Left Eye view, +0.5 for Right Eye view.
    separation : float
        Interocular separation factor relative to image width.
    convergence : float
        Normalized depth of the zero-disparity screen plane.
    inpaint_method : str
        Algorithm for hole inpainting: 'fast', 'telea', or 'edge_fill'.
    """
    h, w = image.shape[:2]
    # Ensure depth is float32 in [0, 1]
    if depth.dtype != np.float32:
        depth = depth.astype(np.float32)
    if depth.max() > 1.0:
        depth = depth / 255.0

    # Resize depth to match image if mismatched
    if depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    # Disparity in pixels: objects with depth > convergence shift opposite to depth < convergence
    disparity = (depth - convergence) * (separation * w) * shift_multiplier

    # Build dense coordinate grid
    x_coords = np.arange(w, dtype=np.float32)
    grid_x = np.broadcast_to(x_coords, (h, w))
    grid_y = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w))

    # Target mapped coordinates (backward mapping map_x)
    # x_source = x_target - disparity
    map_x = (grid_x - disparity).astype(np.float32)
    map_y = grid_y.astype(np.float32)

    # Remap image with bilinear interpolation
    warped = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    # Disocclusion hole detection: check out-of-bounds or severe stretch
    hole_mask = (map_x < 0) | (map_x >= (w - 1))
    # Also detect stretch discontinuities in gradient
    dx = np.diff(map_x, axis=1, append=map_x[:, -1:])
    stretch_holes = (dx <= 0.05) | (dx >= 3.0)
    hole_mask = (hole_mask | stretch_holes).astype(np.uint8) * 255

    # If no holes, return directly
    if not np.any(hole_mask):
        return warped

    # Inpaint holes
    if inpaint_method == "telea":
        # Fast marching Telea inpainting
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated_mask = cv2.dilate(hole_mask, kernel, iterations=1)
        warped = cv2.inpaint(warped, dilated_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    elif inpaint_method == "edge_fill":
        # Directional horizontal edge clamp filling
        warped_clean = warped.copy()
        for y in range(h):
            row_holes = np.where(hole_mask[y] > 0)[0]
            if len(row_holes) == 0:
                continue
            # Fill with nearest valid horizontal neighbor
            for x in row_holes:
                # search left
                left_x = x - 1
                while left_x >= 0 and hole_mask[y, left_x] > 0:
                    left_x -= 1
                # search right
                right_x = x + 1
                while right_x < w and hole_mask[y, right_x] > 0:
                    right_x += 1
                if left_x >= 0 and right_x < w:
                    warped_clean[y, x] = warped[y, left_x] if shift_multiplier > 0 else warped[y, right_x]
                elif left_x >= 0:
                    warped_clean[y, x] = warped[y, left_x]
                elif right_x < w:
                    warped_clean[y, x] = warped[y, right_x]
        warped = warped_clean
    else:  # "fast": vectorized border clamp + blur fill
        blurred = cv2.GaussianBlur(warped, (7, 7), 0)
        # Horizontal clamp fallback
        clamped_x = np.clip(map_x, 0, w - 1).astype(np.float32)
        clamped_warp = cv2.remap(image, clamped_x, map_y, interpolation=cv2.INTER_NEAREST)
        mask_f = (hole_mask.astype(np.float32) / 255.0)[:, :, None]
        warped = (warped.astype(np.float32) * (1.0 - mask_f) + clamped_warp.astype(np.float32) * mask_f).astype(np.uint8)

    return warped


def synthesize_stereo_pair(
    image: np.ndarray,
    depth: np.ndarray,
    separation: float = 0.02,
    convergence: float = 0.5,
    inpaint_method: str = "fast",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Left-Eye and Right-Eye stereoscopic views from a 2D image and depth map.

    Returns (left_view, right_view).
    """
    left_view = warp_dibr_view(
        image, depth, -0.5, separation, convergence, inpaint_method=inpaint_method
    )
    right_view = warp_dibr_view(
        image, depth, +0.5, separation, convergence, inpaint_method=inpaint_method
    )
    return left_view, right_view


def render_anaglyph(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    mode: str = "dubois",
) -> np.ndarray:
    """Render Left and Right views into a single Red-Cyan Anaglyph 3D frame.

    Compatible with standard Red-Cyan 3D glasses on any screen.
    """
    l_f = left_rgb.astype(np.float32)
    r_f = right_rgb.astype(np.float32)

    if mode == "half_color":
        mat_l, mat_r = HALF_COLOR_LEFT, HALF_COLOR_RIGHT
    else:  # default "dubois"
        mat_l, mat_r = DUBOIS_LEFT, DUBOIS_RIGHT

    # Matrix multiplication per pixel: [H, W, 3] @ [3, 3].T
    out_l = np.einsum("hwc,dc->hwd", l_f, mat_l)
    out_r = np.einsum("hwc,dc->hwd", r_f, mat_r)

    anaglyph = np.clip(out_l + out_r, 0.0, 255.0).astype(np.uint8)
    return anaglyph


def render_side_by_side(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    half: bool = True,
) -> np.ndarray:
    """Render Left and Right views into Side-by-Side (SBS) format.

    If half=True: Left and Right are squeezed to W//2 x H and placed side-by-side (output: W x H).
    If half=False: Full resolution side-by-side (output: 2W x H).
    """
    h, w = left_rgb.shape[:2]
    if half:
        w_half = w // 2
        l_squeezed = cv2.resize(left_rgb, (w_half, h), interpolation=cv2.INTER_AREA)
        r_squeezed = cv2.resize(right_rgb, (w - w_half, h), interpolation=cv2.INTER_AREA)
        return np.concatenate([l_squeezed, r_squeezed], axis=1)
    return np.concatenate([left_rgb, right_rgb], axis=1)


def render_over_under(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    half: bool = True,
) -> np.ndarray:
    """Render Left and Right views into Over-Under (Top-Bottom) format.

    If half=True: Top and Bottom are squeezed to W x H//2 (output: W x H).
    If half=False: Full resolution stacked (output: W x 2H).
    """
    h, w = left_rgb.shape[:2]
    if half:
        h_half = h // 2
        l_squeezed = cv2.resize(left_rgb, (w, h_half), interpolation=cv2.INTER_AREA)
        r_squeezed = cv2.resize(right_rgb, (w, h - h_half), interpolation=cv2.INTER_AREA)
        return np.concatenate([l_squeezed, r_squeezed], axis=0)
    return np.concatenate([left_rgb, right_rgb], axis=0)


def render_stereo_frame(
    image_rgb: np.ndarray,
    depth_map: np.ndarray,
    cfg: Stereo3DConfig,
) -> np.ndarray:
    """Process one 2D image and depth map into the configured 3D stereoscopic format.

    ``image_rgb`` must be **RGB** (the anaglyph Dubois matrices are R/G/B; feeding
    BGR swaps red and blue).  Returns RGB for anaglyph/SBS/OU as well — convert at
    the BGR boundary (see depth_pass._render_stereo_bgr)."""
    left, right = synthesize_stereo_pair(
        image_rgb,
        depth_map,
        separation=cfg.separation,
        convergence=cfg.convergence,
        inpaint_method=cfg.inpaint_method,
    )

    fmt = cfg.format.lower()
    if fmt == "half_sbs":
        return render_side_by_side(left, right, half=True)
    if fmt == "full_sbs":
        return render_side_by_side(left, right, half=False)
    if fmt in ("anaglyph", "anaglyph_red_cyan"):
        return render_anaglyph(left, right, mode=cfg.anaglyph_mode)
    if fmt == "half_ou":
        return render_over_under(left, right, half=True)
    if fmt == "full_ou":
        return render_over_under(left, right, half=False)

    # Fallback to half_sbs
    return render_side_by_side(left, right, half=True)
