"""Disk spool for HWC uint8 frames — bounded-RAM handoff between pipeline stages.

Pipeline stages must never co-reside in GPU VRAM, so every stage has to finish
producing its frames before the next stage's model loads.  The previous
approach collected a whole segment with ``list(...)``, which holds
``H * W * 3`` bytes per frame in system RAM — ~15 GB for 600 4K frames, and
twice that while one list replaces the next.  A raw temp file keeps RAM flat
(about one frame per stage boundary) at the cost of sequential disk I/O.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

log = logging.getLogger(__name__)


class FrameSpool:
    """A raw HWC uint8 frame file plus the geometry needed to read it back.

    :meth:`write` consumes an iterator to EOF; iterating the spool yields the
    frames back in order.  Frames are copied on read (writable arrays).
    """

    def __init__(self, path: str | Path, width: int, height: int):
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3
        self.count = 0

    def write(self, frames: Iterable[np.ndarray]) -> int:
        """Write every HWC uint8 frame from ``frames``; returns the frame count."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with self.path.open("wb") as fh:
            for frame in frames:
                if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
                    raise ValueError(
                        f"FrameSpool expects ({self.height}, {self.width}, 3) uint8 frames, "
                        f"got shape {frame.shape} dtype {frame.dtype}"
                    )
                fh.write(np.ascontiguousarray(frame).tobytes())
                n += 1
        self.count = n
        return n

    def __iter__(self) -> Iterator[np.ndarray]:
        with self.path.open("rb") as fh:
            while True:
                buf = fh.read(self.frame_bytes)
                if not buf:
                    return
                if len(buf) != self.frame_bytes:
                    raise OSError(
                        f"Truncated frame spool {self.path.name}: {len(buf)} of {self.frame_bytes} bytes"
                    )
                yield np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3).copy()

    def close(self) -> None:
        """Delete the spool file (cleanup must never fail a job)."""
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - filesystem quirks
            log.debug("Could not remove frame spool %s: %s", self.path, exc)
