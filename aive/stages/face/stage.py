"""Face restoration pipeline stage.

Detects faces in video frames, aligns to canonical 512x512 space, enhances them
with a face-restoration model (CodeFormer or GFPGAN v1.4, see ``models.py``),
and blends them back into the full-resolution video with a feathered mask.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from ...core.jobqueue import check_control
from ...core.orchestrator import Stage, StageContext
from .aligner import FaceAligner
from .models import FaceRestorationRunner

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceConfig:
    """Configuration for the face restoration stage."""

    enabled: bool = False
    model: str = "codeformer"  # codeformer | gfp_transformer (see face/models.py)
    fidelity: float = 0.90  # restoration strength: 1.0 = full model output, lower blends toward the input
    detection_threshold: float = 0.50  # confidence score threshold for face detection


class FaceStage(Stage):
    """Pipeline stage executing face detection, alignment, enhancement and blending."""

    name = "face"

    def __init__(self, cfg: FaceConfig):
        self.cfg = cfg
        self._aligner: FaceAligner | None = None
        self._runner: FaceRestorationRunner | None = None
        self.faces_restored = 0

    def _get_runner(self) -> FaceRestorationRunner:
        """Build the runner on first use.  Failures propagate: running the stage
        with missing/mismatched weights would silently corrupt faces."""
        if self._runner is None:
            from ...models.downloader import download_model
            from ...models.registry import get_model

            info = get_model(self.cfg.model, task="face")
            weights_path = download_model(info)
            self._runner = FaceRestorationRunner(self.cfg.model, weights_path=weights_path)
        return self._runner

    def _get_aligner(self) -> FaceAligner:
        if self._aligner is None:
            self._aligner = FaceAligner(score_thresh=self.cfg.detection_threshold)
        return self._aligner

    def process(self, frames: Iterator[np.ndarray], ctx: StageContext) -> Iterator[np.ndarray]:
        ctl = getattr(ctx, "control", None)
        aligner = self._get_aligner()
        runner = self._get_runner()

        log.info("Starting face restoration stage with model '%s' (fidelity=%.2f)", self.cfg.model, self.cfg.fidelity)

        for frame in frames:
            check_control(ctl)
            # Detect faces in current frame
            detected_faces = aligner.detect_and_align(frame)

            if not detected_faces:
                yield frame
                continue

            out_frame = frame.copy()
            for face in detected_faces:
                # Enhance aligned 512x512 face crop (strength applied inside the
                # runner; the paste mask stays full-opacity so it is not applied twice).
                enhanced_crop = runner(face.aligned_crop, fidelity=self.cfg.fidelity)
                # Blend restored face back into the frame with soft feathered alpha
                out_frame = FaceAligner.blend_restored_face(
                    out_frame,
                    enhanced_crop,
                    face.inv_affine_mat,
                    fidelity_weight=1.0,
                )
                self.faces_restored += 1

            yield out_frame

    def unload(self) -> None:
        """Release GPU tensors held by the face restoration runner."""
        if self._runner is not None:
            self._runner.unload()
            self._runner = None
        self._aligner = None
