"""Widescreen aspect-ratio adaptation stage (non-widescreen to 16:9/21:9).

Transforms 4:3, 1:1, or vertical video into widescreen without uniform stretching
or destructive cropping.

Supported Expansion Modes:
1. **anamorphic_smart** — non-linear horizontal "Superview" mapping.  A centred
   plateau of the frame is kept at exactly 1:1 horizontal pixel scale, and the
   lateral margins absorb the stretch through a smooth monotone scale ramp up to a
   capped edge stretch (4x with the default cap).  The 1:1 plateau is limited by
   geometry: filling a wider frame while the centre stays 1:1 needs the margins to
   take all the stretch, so the requested ``center_safe_ratio`` is capped at the
   largest feasible plateau (e.g. 4:3 -> 16:9 allows ~33% of the width at 1:1 with
   a 4x edge cap; without the cap the limit is 2*q - 1).  Ratios too wide for any
   1:1 centre (> ~1.6x with the cap) fall back to uniform horizontal scaling.
2. **ambient_fill** — centres the original at true aspect ratio and fills the
   lateral wings with a stretched, blurred, dimmed copy of the frame and soft
   drop-shadows at the borders.
3. **mirror_outfill** (persisted as ``generative_outpaint`` for settings
   compatibility) — fills the wings by mirror-reflecting the adjacent margins of
   the frame, with a feathered seam blend at the border.  This is a reflection,
   **not** a generative model and it has no optical-flow temporal propagation
   (earlier docstrings claimed both).
4. **ltx_outpaint** — real generative outpainting: the clip is expanded to the
   target aspect with LTX-2.5 22B + the In-Outpainting IC-LoRA through WanGP
   (``outpaint.py`` / ``engines/helpers/engine_outpaint.py``, whole clip in
   ~2 s windows).  Output frames are downscaled to the stage's target dimensions;
   needs ``python engines/setup_engines.py ltx``.
5. **ideogram_outpaint** — generative outpainting for **single images** (the Image tab):
   the picture is padded with flat gray to the target aspect and Ideogram 4.6 + the
   Outpaint LoRA (``ideogram_outpaint.py`` / ``engines/helpers/engine_ideogram.py``)
   paints the new area; the original pixels are pasted back.  Needs
   ``python engines/setup_engines.py ideogram``; a video stream raises a clear error.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from ...core.jobqueue import check_control
from ...core.orchestrator import Stage, StageContext

log = logging.getLogger(__name__)

# Smallest allowed source-pixels-per-target-pixel at the frame edge: 0.25 = up to
# 4x horizontal stretch in the far margin.  Bounds how far the wings smear.
_EDGE_P_MIN = 0.25
_MAX_PLATEAU = 0.90  # never keep more than 90% of the width at 1:1


@dataclass(frozen=True)
class WidescreenConfig:
    """Settings for widescreen aspect ratio expansion."""

    enabled: bool = False
    target_aspect: str = "16:9"  # "16:9" (1.777) | "21:9" (2.333) | "custom"
    custom_ratio: float = 16.0 / 9.0
    mode: str = "anamorphic_smart"  # anamorphic_smart | ambient_fill | generative_outpaint
    center_safe_ratio: float = 0.60  # requested 1:1 centre fraction (capped by geometry, see anamorphic_plan)
    ambient_blur: int = 45  # for ambient fill: Gaussian blur kernel size (odd integer)
    # ltx_outpaint (generative, LTX-2.5 22B + In-Outpainting IC-LoRA via WanGP)
    outpaint_resolution: str = "auto"  # auto | 1280x704 | 1536x640 | 1280x960 | 1024x1024 | 704x1280
    outpaint_prompt: str = ""  # optional prompt for the generated regions (empty -> neutral prompt)
    outpaint_seed: int = 42
    outpaint_window_frames: int = 49  # frames per WanGP window (8k+1; 49 = ~2 s at 24 fps)
    # ideogram_outpaint (image-only: Ideogram 4.6 + ausboss/Ideogram-4.6-Dev-Outpaint-LoRA)
    outpaint_strength: float = 0.5  # Outpaint LoRA strength (0.5 recommended, 1.0 also works)
    outpaint_variant: str = "fp8"  # Ideogram 4.6 weight variant (fp8 | nf4)

    def aspect_value(self) -> float:
        if self.target_aspect == "16:9":
            return 16.0 / 9.0
        if self.target_aspect == "21:9":
            return 21.0 / 9.0
        return max(1.0, float(self.custom_ratio))


def compute_target_dimensions(in_w: int, in_h: int, target_aspect: float) -> tuple[int, int]:
    """Compute target (width, height) preserving height and expanding width to target aspect ratio.

    Ensures both dimensions are multiples of 4 (required by encoders and SR models).
    """
    target_h = in_h
    raw_w = int(round(target_h * target_aspect))
    # Must be at least in_w and a multiple of 4
    target_w = max(in_w, (raw_w + 3) // 4 * 4)
    target_h = (target_h + 3) // 4 * 4
    return (target_w, target_h)


# -- anamorphic mapping ---------------------------------------------------------------
# The map is defined by its local horizontal scale profile p(u) = source pixels per
# target pixel, with u the centred target coordinate in [-1, 1]:
#
#   p(u) = 1                                    for |u| <= c    (exact 1:1 centre)
#        = 1 - (1 - p_edge) * smoothstep(t)     for |u| >  c    (t = (|u|-c)/(1-c))
#
# p_edge is fixed by the requirement that the whole source width maps exactly onto
# the whole target width:  q = (w-1)/(W-1) = (1+c)/2 + (1-c)*p_edge/2, hence
# p_edge = 2(q-c)/(1-c) - 1.  A plateau of c needs every unit of stretch to come
# from the margins, so requiring p_edge >= _EDGE_P_MIN caps the plateau at
# c_max = (2q - 1 - p_min)/(1 - p_min); larger requests are clamped to c_max.


def _smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def anamorphic_plan(width: int, target_w: int, center_safe_ratio: float) -> dict:
    """Feasible parameters of the anamorphic map (pure math, unit-testable).

    Returns ``{"mode", "c", "p_edge", "stretch", "requested"}`` where ``c`` is the
    effective 1:1 plateau fraction of the target width, ``p_edge`` the source-px
    per target-px at the frame edge and ``stretch`` its reciprocal (max horizontal
    magnification at the edge).  ``mode`` is ``"uniform"`` when no 1:1 centre fits.
    """
    q = (width - 1) / max(1, target_w - 1) if target_w > width else 1.0
    c_max = (2.0 * q - 1.0 - _EDGE_P_MIN) / (1.0 - _EDGE_P_MIN)
    if target_w <= width or c_max < 0.0:
        return {
            "mode": "uniform",
            "c": 0.0,
            "p_edge": 1.0,
            "stretch": 1.0 / max(q, 1e-9),
            "requested": float(center_safe_ratio),
        }
    c = float(min(max(center_safe_ratio, 0.0), c_max, _MAX_PLATEAU))
    p_edge = 2.0 * (q - c) / (1.0 - c) - 1.0
    return {
        "mode": "anamorphic",
        "c": c,
        "p_edge": p_edge,
        "stretch": 1.0 / max(p_edge, 1e-9),
        "requested": float(center_safe_ratio),
    }


def anamorphic_xmap(width: int, target_w: int, center_safe_ratio: float) -> np.ndarray:
    """Source-x coordinate for every target-x column (float32, length ``target_w``).

    Monotone, ``xmap[0] == 0`` and ``xmap[-1] == width - 1``, with slope 1.0
    (1:1 pixel scale) across the plateau.
    """
    W = int(target_w)
    plan = anamorphic_plan(width, W, center_safe_ratio)
    if plan["mode"] == "uniform" or W == width:
        return np.linspace(0.0, width - 1, W, dtype=np.float32)

    c, p_edge = plan["c"], plan["p_edge"]
    q = (width - 1) / (W - 1)

    u = 2.0 * np.arange(W, dtype=np.float64) / (W - 1) - 1.0
    au = np.abs(u)
    # I(s) = integral_0^s p = source fraction covered by target distance s.
    i_of = np.empty_like(au)
    inside = au <= c
    i_of[inside] = au[inside]
    t = (au[~inside] - c) / (1.0 - c)
    r_int = t ** 3 - 0.5 * t ** 4  # integral of smoothstep
    i_of[~inside] = au[~inside] - (1.0 - p_edge) * (1.0 - c) * r_int

    signed = np.copysign(i_of / q, u)
    return ((width - 1) / 2.0 * (1.0 + signed)).astype(np.float32)


def anamorphic_smart_expand(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    center_safe_ratio: float = 0.60,
) -> np.ndarray:
    """Non-linear anamorphic horizontal expansion ("Superview").

    The central plateau (``anamorphic_plan(...)["c"]`` of the width) keeps an exact
    1:1 horizontal pixel scale; the margins stretch smoothly up to the capped edge
    stretch.  See the module docstring for the geometry of the cap.
    """
    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        return frame

    # Resize height if needed (rounding to a multiple of 4 at most)
    if h != target_h:
        frame = cv2.resize(frame, (w, target_h), interpolation=cv2.INTER_LANCZOS4)
        h = target_h
    if w == target_w:
        return frame

    xs = anamorphic_xmap(w, target_w, center_safe_ratio)
    map_x = np.broadcast_to(xs[None, :], (h, target_w))
    map_y = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, target_w))

    return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def ambient_fill_expand(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    blur_kernel: int = 45,
) -> np.ndarray:
    """Smart ambient fill: centers original video and fills lateral wings with blurred, dimmed reflection."""
    h, w = frame.shape[:2]
    if h != target_h:
        frame = cv2.resize(frame, (int(round(w * target_h / h)), target_h), interpolation=cv2.INTER_LANCZOS4)
        h, w = frame.shape[:2]

    if w >= target_w:
        return frame[:, :target_w]

    total_pad = target_w - w
    pad_left = total_pad // 2
    pad_right = total_pad - pad_left

    # Create background by stretching and heavily blurring the original frame
    bg = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    # Slightly dim the background to maintain focus on the main video
    bg = (bg.astype(np.float32) * 0.70).astype(np.uint8)

    # Place sharp original in center
    bg[:, pad_left : pad_left + w] = frame

    # Add subtle vertical drop shadow on the left and right border of the original
    shadow_w = min(16, pad_left, pad_right)
    if shadow_w > 0:
        grad = np.linspace(0.4, 1.0, shadow_w, dtype=np.float32)
        bg[:, pad_left - shadow_w : pad_left] = (
            bg[:, pad_left - shadow_w : pad_left].astype(np.float32) * grad[None, :, None]
        ).astype(np.uint8)
        bg[:, pad_left + w : pad_left + w + shadow_w] = (
            bg[:, pad_left + w : pad_left + w + shadow_w].astype(np.float32) * grad[::-1][None, :, None]
        ).astype(np.uint8)

    return bg


def mirror_outfill_frame(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    pad_left: int,
    pad_right: int,
) -> np.ndarray:
    """Fill the lateral wings by mirror-reflecting adjacent margins (+ feathered seam).

    A reflection, not a generative model: the wing content is the horizontally
    flipped border strip of the frame (resized when the wing is wider than the
    source), cross-faded 16 px into the frame at the seam.
    """
    h, w = frame.shape[:2]
    out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    out[:, pad_left : pad_left + w] = frame

    # Left wing: mirror the adjacent margin, feather the seam
    if pad_left > 0:
        reflect_w = min(w, pad_left)
        reflected = cv2.flip(frame[:, :reflect_w], 1)
        if pad_left <= reflect_w:
            left_wing = reflected[:, -pad_left:]
        else:
            left_wing = cv2.resize(reflected, (pad_left, target_h), interpolation=cv2.INTER_LINEAR)

        seam_w = min(16, pad_left)
        blend_mask = np.linspace(0.0, 1.0, seam_w, dtype=np.float32)[None, :, None]
        left_wing[:, -seam_w:] = (
            left_wing[:, -seam_w:].astype(np.float32) * (1.0 - blend_mask)
            + frame[:, :seam_w].astype(np.float32) * blend_mask
        ).astype(np.uint8)
        out[:, :pad_left] = left_wing

    # Right wing
    if pad_right > 0:
        reflect_w = min(w, pad_right)
        reflected = cv2.flip(frame[:, -reflect_w:], 1)
        if pad_right <= reflect_w:
            right_wing = reflected[:, :pad_right]
        else:
            right_wing = cv2.resize(reflected, (pad_right, target_h), interpolation=cv2.INTER_LINEAR)

        seam_w = min(16, pad_right)
        blend_mask = np.linspace(1.0, 0.0, seam_w, dtype=np.float32)[None, :, None]
        right_wing[:, :seam_w] = (
            frame[:, -seam_w:].astype(np.float32) * blend_mask
            + right_wing[:, :seam_w].astype(np.float32) * (1.0 - blend_mask)
        ).astype(np.uint8)
        out[:, pad_left + w :] = right_wing

    return out


# Backwards-compatible alias: the mode id persisted in settings is still
# "generative_outpaint"; the implementation has always been a mirror reflection.
generative_outpaint_frame = mirror_outfill_frame


class WidescreenStage(Stage):
    """Pipeline stage that converts non-widescreen video into widescreen."""

    name = "widescreen"

    def __init__(self, cfg: WidescreenConfig):
        self.cfg = cfg

    def output_dims(self, ctx: StageContext) -> tuple[int, int]:
        if not self.cfg.enabled:
            return (ctx.width, ctx.height)
        aspect = self.cfg.aspect_value()
        current_aspect = ctx.width / max(1, ctx.height)
        # If already wider or equal to target aspect ratio, no change
        if current_aspect >= aspect - 0.02:
            return (ctx.width, ctx.height)
        return compute_target_dimensions(ctx.width, ctx.height, aspect)

    def process(self, frames: Iterator[np.ndarray], ctx: StageContext) -> Iterator[np.ndarray]:
        if not self.cfg.enabled:
            yield from frames
            return

        target_w, target_h = self.output_dims(ctx)
        current_aspect = ctx.width / max(1, ctx.height)
        aspect = self.cfg.aspect_value()

        # If already widescreen, pass through
        if current_aspect >= aspect - 0.02:
            yield from frames
            return

        mode = self.cfg.mode
        if mode == "ltx_outpaint":
            yield from self._ltx_outpaint(frames, ctx, target_w, target_h, aspect)
            return
        if mode == "ideogram_outpaint":
            yield from self._ideogram_outpaint(frames, ctx, target_w, target_h)
            return
        pad_left = (target_w - ctx.width) // 2
        pad_right = target_w - ctx.width - pad_left

        if mode == "anamorphic_smart":
            plan = anamorphic_plan(ctx.width, target_w, self.cfg.center_safe_ratio)
            if plan["mode"] == "uniform":
                log.info(
                    "Widescreen anamorphic %dx%d -> %dx%d: target is too wide for a 1:1 centre "
                    "(requested %.0f%%) -> uniform horizontal scale",
                    ctx.width, ctx.height, target_w, target_h, self.cfg.center_safe_ratio * 100,
                )
            elif plan["c"] < self.cfg.center_safe_ratio - 1e-6:
                log.info(
                    "Widescreen anamorphic %dx%d -> %dx%d: 1:1 centre capped at %.0f%% of width "
                    "(requested %.0f%%), edge stretch up to %.1fx",
                    ctx.width, ctx.height, target_w, target_h,
                    plan["c"] * 100, self.cfg.center_safe_ratio * 100, plan["stretch"],
                )

        for frame in frames:
            check_control(ctx.control)
            if mode == "anamorphic_smart":
                out = anamorphic_smart_expand(frame, target_w, target_h, self.cfg.center_safe_ratio)
            elif mode == "ambient_fill":
                out = ambient_fill_expand(frame, target_w, target_h, self.cfg.ambient_blur)
            else:  # mode id kept for settings compatibility: mirror outfill
                out = mirror_outfill_frame(frame, target_w, target_h, pad_left, pad_right)
            yield out

    def _ltx_outpaint(
        self,
        frames: Iterator[np.ndarray],
        ctx: StageContext,
        target_w: int,
        target_h: int,
        aspect: float,
    ) -> Iterator[np.ndarray]:
        """Generative expansion through WanGP (LTX-2.5 22B + In-Outpainting IC-LoRA)."""
        from .outpaint import outpaint_frames  # lazy: keeps WanGP helper imports out of the UI

        out = outpaint_frames(
            frames,
            width=ctx.width,
            height=ctx.height,
            target_w=target_w,
            target_h=target_h,
            aspect=aspect,
            resolution=self.cfg.outpaint_resolution,
            prompt=self.cfg.outpaint_prompt,
            seed=self.cfg.outpaint_seed,
            window_frames=self.cfg.outpaint_window_frames,
            ctl=ctx.control,
        )
        for frame in out:
            check_control(ctx.control)
            yield frame

    def _ideogram_outpaint(
        self,
        frames: Iterator[np.ndarray],
        ctx: StageContext,
        target_w: int,
        target_h: int,
    ) -> Iterator[np.ndarray]:
        """Ideogram 4.6 + Outpaint LoRA expansion — single images only (the Image tab)."""
        from .ideogram_outpaint import ideogram_outpaint_frame  # lazy: keeps engine imports out of the UI

        it = iter(frames)
        first = next(it, None)
        if first is None:
            return
        if next(it, None) is not None:
            raise ValueError(
                "The widescreen mode 'Ideogram 4.6 outpaint' works on single images (the Image tab). "
                "For a video use 'ltx_outpaint' (LTX-2.5 In-Outpainting IC-LoRA) or a non-generative mode."
            )
        check_control(ctx.control)
        yield ideogram_outpaint_frame(
            first,
            target_w,
            target_h,
            prompt=self.cfg.outpaint_prompt,
            strength=self.cfg.outpaint_strength,
            seed=self.cfg.outpaint_seed,
            variant=self.cfg.outpaint_variant,
            control=ctx.control,
        )

    def unload(self) -> None:
        """Nothing resident."""
