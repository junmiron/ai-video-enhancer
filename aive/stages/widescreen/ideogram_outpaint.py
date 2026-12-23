"""Generative image widescreen outpainting with Ideogram 4.6 + the Outpaint LoRA.

ausboss/Ideogram-4.6-Dev-Outpaint-LoRA (rank 32, alpha 32, 212 MB) turns Ideogram 4.6 Dev into
an outpainter: pad the picture to the target canvas with flat gray ``#808080``, give that canvas
as the reference image with the LoRA's trigger instruction, and the model fills the gray with
more of the scene while the original picture stays where it is.  ``engines/helpers/engine_ideogram.py``
does the sampling (12 steps, mu 1.25 / std 2.25 / alpha 0.25, LoRA strength 0.5) and the Snapback
(change threshold 255, blur 0, feather 24 px, shade match) — the same recipe as the card's
ComfyUI workflow (``ideogram-4.6-dev-rotate-outpaint.json``).

It is an **image** mode: it works on the single frame of the Image tab.  The LoRA was trained on
canvases of 0.9-1.5 MP with the picture covering 42-93 % of the canvas, so the canvas is planned
at about 1.4 MP and the result is resized to the stage's target size; the original pixels are
then pasted back at full resolution with a feathered seam.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..ideogram import (
    IDEOGRAM_OUTPAINT_LORA,
    IDEOGRAM_OUTPAINT_PROMPT,
    IDEOGRAM_OUTPAINT_STRENGTH,
    ideogram_installed,
    ideogram_outpaint_edit,
    ideogram_outpaint_hint,
    ideogram_outpaint_lora,
)

log = logging.getLogger(__name__)

#: flat gray the LoRA fills (#808080)
GRAY_VALUE = 128
#: trained canvas range: 0.9-1.5 MP; the card's workflow pads to about 1.4 MP
MAX_CANVAS_MP = 1.4
#: both canvas sides are multiples of 32 (Ideogram 4.6 reference/output grid)
GRID = 32
MIN_CANVAS_SIDE = 256
#: Snapback feather (the card's workflow: threshold 255, blur 0, feather 24)
FEATHER_PX = 24
DEFAULT_STRENGTH = IDEOGRAM_OUTPAINT_STRENGTH


def outpaint_prompt(extra: str = "") -> str:
    """The LoRA's trigger instruction, plus an optional sentence about what belongs in the new area."""
    extra = str(extra or "").strip()
    return f"{IDEOGRAM_OUTPAINT_PROMPT} {extra}" if extra else IDEOGRAM_OUTPAINT_PROMPT


def outpaint_ready(variant: str = "fp8") -> bool:
    """True when the Ideogram engine (+ weights) and the Outpaint LoRA are installed."""
    return ideogram_installed(variant) and ideogram_outpaint_lora().is_file()


def outpaint_hint() -> str:
    return ideogram_outpaint_hint()


def _round_to(value: float, grid: int = GRID) -> int:
    return max(grid, int(round(float(value) / grid)) * grid)


def plan_canvas(
    width: int,
    height: int,
    target_w: int,
    target_h: int,
    max_mp: float = MAX_CANVAS_MP,
) -> dict:
    """Canvas layout for the outpaint (pure math, unit-testable).

    The target is scaled down (never up) to at most ``max_mp`` megapixels and snapped to the
    32 px grid, so the picture covers the same fraction wherever the canvas is placed.  The
    source spans the full canvas height (the stage keeps the height and widens the frame).
    Returns the canvas size, the scale, the source rectangle in canvas coordinates and the
    source rectangle in the final target-size image.
    """
    area = max(1, int(target_w) * int(target_h))
    scale = min(1.0, (float(max_mp) * 1e6 / area) ** 0.5)
    scale = max(scale, MIN_CANVAS_SIDE / float(max(1, min(int(target_w), int(target_h)))))
    canvas_w = max(MIN_CANVAS_SIDE, _round_to(int(target_w) * scale))
    canvas_h = max(MIN_CANVAS_SIDE, _round_to(int(target_h) * scale))
    src_h = canvas_h
    src_w = max(1, min(canvas_w, int(round(int(width) * canvas_h / float(max(1, int(height)))))))
    src_x = (canvas_w - src_w) // 2

    tw, th = int(target_w), int(target_h)
    src_w_t = max(1, min(tw, int(round(int(width) * th / float(max(1, int(height)))))))
    src_x_t = (tw - src_w_t) // 2
    return {
        "canvas_w": canvas_w,
        "canvas_h": canvas_h,
        "scale": float(scale),
        "src_canvas": (src_x, 0, src_w, src_h),
        "src_target": (src_x_t, 0, src_w_t, th),
        "target_w": tw,
        "target_h": th,
        "source_w": int(width),
        "source_h": int(height),
    }


def _resize(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    if frame.shape[1] == w and frame.shape[0] == h:
        return frame
    interp = cv2.INTER_AREA if (w < frame.shape[1] or h < frame.shape[0]) else cv2.INTER_LANCZOS4
    return cv2.resize(frame, (w, h), interpolation=interp)


def make_canvas(frame: np.ndarray, plan: dict) -> tuple[np.ndarray, np.ndarray]:
    """Flat-gray canvas with the source placed in the middle, and its paint mask (255 = gray)."""
    cw, ch = plan["canvas_w"], plan["canvas_h"]
    x0, y0, sw, sh = plan["src_canvas"]
    canvas = np.full((ch, cw, 3), GRAY_VALUE, dtype=np.uint8)
    canvas[y0 : y0 + sh, x0 : x0 + sw] = _resize(frame, sw, sh)
    mask = np.full((ch, cw), 255, dtype=np.uint8)
    mask[y0 : y0 + sh, x0 : x0 + sw] = 0
    return canvas, mask


def finish_outpaint(result: np.ndarray, frame: np.ndarray, plan: dict, feather: int = FEATHER_PX) -> np.ndarray:
    """Resize the outpainted canvas to the target size and paste the original pixels back.

    The original source goes back at full resolution; the seam inside its left/right edge is
    feathered over ``feather`` px toward the generated wings (top/bottom are the frame edge).
    """
    tw, th = plan["target_w"], plan["target_h"]
    out = np.ascontiguousarray(_resize(result, tw, th)).copy()
    x0, y0, sw, sh = plan["src_target"]
    src = _resize(frame, sw, sh)
    f = int(max(0, min(int(feather), sw // 2)))
    if f > 0:
        alpha = np.ones((sh, sw), np.float32)
        ramp = np.linspace(0.0, 1.0, f + 2, dtype=np.float32)[1:-1]
        alpha[:, :f] = np.minimum(alpha[:, :f], ramp[None, :])
        alpha[:, -f:] = np.minimum(alpha[:, -f:], ramp[::-1][None, :])
        a = alpha[..., None]
        region = out[y0 : y0 + sh, x0 : x0 + sw].astype(np.float32)
        out[y0 : y0 + sh, x0 : x0 + sw] = np.clip(src * a + region * (1.0 - a), 0, 255).astype(np.uint8)
    else:
        out[y0 : y0 + sh, x0 : x0 + sw] = src
    return out


def ideogram_outpaint_frame(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    prompt: str = "",
    strength: float = DEFAULT_STRENGTH,
    seed: int = 42,
    variant: str = "fp8",
    max_mp: float = MAX_CANVAS_MP,
    control=None,
) -> np.ndarray:
    """Expand one RGB uint8 image to (target_w, target_h) with Ideogram 4.6 + the Outpaint LoRA."""
    h, w = frame.shape[:2]
    plan = plan_canvas(w, h, target_w, target_h, max_mp)
    canvas, mask = make_canvas(frame, plan)
    full_prompt = outpaint_prompt(prompt)
    result = ideogram_outpaint_edit(
        canvas, mask, full_prompt, variant=variant, seed=int(seed), strength=float(strength), control=control,
    )
    out = finish_outpaint(result, frame, plan)
    log.info(
        "Ideogram 4.6 outpaint %dx%d -> %dx%d (canvas %dx%d, %.2f MP, LoRA strength %.2f, seed %d)",
        w, h, target_w, target_h, plan["canvas_w"], plan["canvas_h"],
        plan["canvas_w"] * plan["canvas_h"] / 1e6, float(strength), int(seed),
    )
    return out
