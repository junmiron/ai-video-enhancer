"""Ghosting repair (design.md §4.3): neighbor-blend deghost.

A ghost is content that matches *neither* temporal neighbor (double-exposure from
FI blending at fast motion / occlusion). The fix pulls the flagged region toward a
similarity-weighted mix of the previous and next processed frames, which directly
reduces its distance to both neighbors — the very quantity the detector measures.
(Priority-2 alternate-RIFE re-interpolation plugs in behind this interface later.)
"""
from __future__ import annotations

import numpy as np

from .base import RepairContext, _blend_region, _neighbor_blend


def repair(ctx: RepairContext) -> tuple[np.ndarray, str]:
    if not (ctx.mask > 0.05).any():
        return ctx.frame, "none"

    # Priority 1: RIFE-assisted motion-compensated re-interpolation
    if ctx.ai_repairs and ctx.center_idx > 0 and ctx.center_idx < len(ctx.window) - 1:
        from .ai import get_rife_repair_runner

        h, w = ctx.frame.shape[:2]
        rife_runner = get_rife_repair_runner(w, h)
        if rife_runner is not None:
            prev_f = ctx.window[ctx.center_idx - 1]
            next_f = ctx.window[ctx.center_idx + 1]
            try:
                # Re-synthesize the center frame at t=0.5 using RIFE motion flow
                interp = rife_runner(prev_f, next_f, 0.5)
                out = _blend_region(ctx.frame, interp, ctx.mask, strength=0.90)
                return out, "rife-reinterp"
            except Exception:
                pass

    # Fallback: CV neighbor blend
    blend = _neighbor_blend(ctx.window, ctx.center_idx)
    if blend is None:
        return ctx.frame, "none"
    out = _blend_region(ctx.frame, blend, ctx.mask, strength=0.85)
    return out, "neighbor-blend"
