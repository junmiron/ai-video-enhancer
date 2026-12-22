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


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = float(iw * ih)
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _temporal_weight(prev_in: np.ndarray, cur_in: np.ndarray, strength: float) -> float:
    """Motion-adaptive temporal blend weight in [0, 0.85].

    Strong when the aligned face barely changed between frames, ~0 when it moved or
    changed expression a lot (so motion is never smeared); ``strength`` is the weight
    at zero motion (0 = off).
    """
    import math

    s = max(0.0, min(0.85, float(strength)))
    if s <= 0.0:
        return 0.0
    d = float(np.mean(np.abs(prev_in.astype(np.float32) - cur_in.astype(np.float32)))) / 255.0
    # 1% mean abs difference or less -> full strength; ~4% -> about a third; 8%+ -> ~0
    k = math.exp(-max(0.0, d - 0.01) / 0.03)
    return max(0.0, min(0.85, s * k))


@dataclass(frozen=True)
class FaceConfig:
    """Configuration for the face restoration stage."""

    enabled: bool = False
    model: str = "codeformer"  # codeformer | gfp_transformer (see face/models.py)
    fidelity: float = 0.90  # restoration strength: 1.0 = full model output, lower blends toward the input
    detection_threshold: float = 0.50  # confidence score threshold for face detection
    # Temporal-stability workflow (optimized face restoration). All off by default:
    # temporal_flow=False keeps the classic per-frame restore.
    temporal_flow: bool = False  # master switch: temporal pre-clean + anchor blend + temporal smooth
    temporal_smooth: float = 0.35  # 0..0.85: blend of the restored crop with the previous frame's (same face)
    anchor_blend: float = 0.15  # 0..0.40: blend of the restored crop with the un-restored aligned crop
    preclean: float = 1.0  # 0..2: temporal pre-clean of the aligned crop before restoration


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

        if self.cfg.temporal_flow:
            yield from self._process_temporal(frames, aligner, runner, ctl)
            return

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

    def _process_temporal(self, frames: Iterator[np.ndarray], aligner, runner, ctl) -> Iterator[np.ndarray]:
        """Temporal-stable face workflow (same face tracked across frames by bbox IoU).

        Per detected face: (1) temporal pre-clean — the aligned crop is blended with the
        previous frame's aligned crop of the same face (motion-adaptive) so the restorer
        sees a temporally consistent input; (2) restore; (3) anchor blend — the restored
        crop is blended with the un-restored aligned crop to keep identity/structure;
        (4) temporal smooth — the restored crop is blended with the previous frame's
        restored crop. All weights are motion-adaptive: big changes disable the blend.
        """
        sm = float(self.cfg.temporal_smooth)
        ab = float(self.cfg.anchor_blend)
        pc = float(self.cfg.preclean)
        log.info(
            "Face restoration (temporal workflow): model '%s' fidelity=%.2f smooth=%.2f anchor=%.2f preclean=%.2f",
            self.cfg.model, self.cfg.fidelity, sm, ab, pc,
        )
        tracks: list[dict] = []
        for frame in frames:
            check_control(ctl)
            faces = aligner.detect_and_align(frame)
            if not faces:
                tracks = []  # nobody on screen: no stale state for the next faces
                yield frame
                continue
            out_frame = frame.copy()
            new_tracks: list[dict] = []
            for face in faces:
                crop = face.aligned_crop  # 512x512 BGR uint8
                prev = None
                best = 0.20  # minimum IoU to treat it as the same face
                for tr in tracks:
                    iou = _bbox_iou(tr["bbox"], face.bbox)
                    if iou >= best:
                        best, prev = iou, tr
                pre = crop
                if prev is not None and pc > 0:
                    w = _temporal_weight(prev["in_crop"], crop, min(0.85, pc * 0.6))
                    if w > 0.0:
                        pre = np.clip(
                            crop.astype(np.float32) * (1.0 - w) + prev["in_crop"].astype(np.float32) * w + 0.5,
                            0, 255,
                        ).astype(np.uint8)
                enhanced = runner(pre, fidelity=self.cfg.fidelity)
                if ab > 0:
                    a = max(0.0, min(0.40, ab))
                    enhanced = np.clip(
                        enhanced.astype(np.float32) * (1.0 - a) + crop.astype(np.float32) * a + 0.5, 0, 255,
                    ).astype(np.uint8)
                if prev is not None and sm > 0:
                    w = _temporal_weight(prev["in_crop"], crop, sm)
                    if w > 0.0:
                        enhanced = np.clip(
                            enhanced.astype(np.float32) * (1.0 - w) + prev["out_crop"].astype(np.float32) * w + 0.5,
                            0, 255,
                        ).astype(np.uint8)
                out_frame = FaceAligner.blend_restored_face(
                    out_frame, enhanced, face.inv_affine_mat, fidelity_weight=1.0,
                )
                self.faces_restored += 1
                new_tracks.append({"bbox": face.bbox, "in_crop": pre, "out_crop": enhanced})
            tracks = new_tracks
            yield out_frame

    def unload(self) -> None:
        """Release GPU tensors held by the face restoration runner."""
        if self._runner is not None:
            self._runner.unload()
            self._runner = None
        self._aligner = None
