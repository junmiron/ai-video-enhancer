"""Sliding-window inference over a frame stream with linear overlap blending.

Clip-based video restorers (VRT, RVRT, BasicVSR++, …) take several frames per
forward pass.  Feeding a whole scene segment in one tensor OOMs (and VRT's
checkpoint is trained on 6-frame windows), while buffering the segment in RAM
re-introduces the memory problem the pipeline spools frames to disk to avoid.
This helper streams frames through overlapping windows:

* only ``window`` input frames (plus the overlapping outputs) are held at once;
* the last ``overlap`` frames of each window are crossfaded linearly into the
  first ``overlap`` frames of the next window (weights sum to exactly 1);
* a short tail (fewer than ``window`` frames) is padded by repeating the last
  frame and trimmed to the real frame count.

``run`` receives a list of exactly ``window`` HWC uint8 frames and must return
a list of the same length.
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np


def _window_weight(j: int, window_index: int, window: int, overlap: int) -> float:
    """Linear crossfade weight for position ``j`` of window ``window_index``."""
    if overlap <= 0:
        return 1.0
    w = 1.0
    if window_index > 0 and j < overlap:
        w *= (j + 0.5) / overlap
    if j >= window - overlap:
        w *= (window - j - 0.5) / overlap
    return w


def iter_windowed_inference(
    frames: Iterator[np.ndarray],
    run: Callable[[list[np.ndarray]], list[np.ndarray]],
    window: int,
    overlap: int,
) -> Iterator[np.ndarray]:
    """Yield ``run``-restored frames from ``frames`` using overlapping windows."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if not 0 <= overlap < window:
        raise ValueError(f"overlap must be in [0, {window - 1}], got {overlap}")
    stride = window - overlap

    it = iter(frames)
    buf: list[np.ndarray] = []
    while len(buf) < window:
        try:
            buf.append(next(it))
        except StopIteration:
            break
    if not buf:
        return

    acc: dict[int, tuple[np.ndarray, float]] = {}  # global index -> (weighted sum, weight sum)
    emitted = 0
    k = 0
    while buf:
        n_valid = len(buf)
        padded = buf if n_valid == window else buf + [buf[-1]] * (window - n_valid)
        outs = run(padded)
        if len(outs) != window:
            raise ValueError(f"run() returned {len(outs)} frames for a {window}-frame window")
        base = k * stride
        for j in range(n_valid):
            w = _window_weight(j, k, window, overlap)
            arr = outs[j].astype(np.float32) * w
            g = base + j
            if g in acc:
                prev, pw = acc[g]
                acc[g] = (prev + arr, pw + w)
            else:
                acc[g] = (arr, w)

        # Frames before base+stride can no longer be affected by a later window.
        limit = min(base + stride, base + n_valid)
        while emitted < limit:
            total, wsum = acc.pop(emitted)
            yield np.clip(np.round(total / wsum), 0, 255).astype(np.uint8)
            emitted += 1

        if n_valid < window:
            break  # input exhausted; whatever remains is flushed below
        nxt: list[np.ndarray] = []
        while len(nxt) < stride:
            try:
                nxt.append(next(it))
            except StopIteration:
                break
        buf = buf[stride:] + nxt
        k += 1

    while acc:
        g = min(acc)
        total, wsum = acc.pop(g)
        yield np.clip(np.round(total / wsum), 0, 255).astype(np.uint8)
