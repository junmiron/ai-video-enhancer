"""Face detection, canonical 5-point alignment, cropping, and inverse feather blending.

Pipeline:
1. Detect faces in full-res frames using YuNet ONNX (FaceDetectorYN).
2. Align and crop to canonical 512x512 FFHQ space via estimateAffinePartial2D.
3. Pass aligned 512x512 crop through the face restoration neural model.
4. Warp restored face back into the source frame with inverse affine transform
   and feathered elliptical alpha blending to avoid boundary seams.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Standard canonical landmarks for 512x512 FFHQ face alignment
# 5 points: left_eye, right_eye, nose, left_mouth_corner, right_mouth_corner
CANONICAL_5PTS = np.array([
    [192.98138, 239.94708],
    [319.01862, 239.94708],
    [256.0, 314.01935],
    [201.04572, 371.41043],
    [310.95428, 371.41043],
], dtype=np.float32)


@dataclass
class DetectedFace:
    """Represents a detected face with canonical alignment transforms."""

    bbox: tuple[int, int, int, int]  # x, y, w, h
    landmarks: np.ndarray  # (5, 2) float32
    score: float
    affine_mat: np.ndarray  # (2, 3) float32 forward affine to 512x512
    inv_affine_mat: np.ndarray  # (2, 3) float32 inverse affine to frame
    aligned_crop: np.ndarray  # (512, 512, 3) uint8


def _default_yunet_path() -> Path:
    """Bundled YuNet ONNX next to the model manifest (works from repo root and
    from a frozen onedir bundle regardless of the process CWD)."""
    try:
        from ...models.registry import default_manifest_path

        bundled = default_manifest_path().parent / "face" / "face_detection_yunet_2023mar.onnx"
        if bundled.is_file():
            return bundled
    except Exception:  # noqa - fall back to the repo-relative path
        pass
    return Path("assets/models/face/face_detection_yunet_2023mar.onnx")


class FaceAligner:
    """Manages face detection and canonical alignment transforms."""

    def __init__(self, detector_onnx_path: str | Path | None = None, score_thresh: float = 0.5):
        self.score_thresh = score_thresh
        self._detector = None
        self._last_dims = (0, 0)
        self.detector_path = detector_onnx_path or _default_yunet_path()

    def _ensure_detector(self, w: int, h: int):
        if self._detector is None or self._last_dims != (w, h):
            if not Path(self.detector_path).is_file():
                from ...models.downloader import download_model
                from ...models.registry import get_model

                info = get_model("face_yunet", task="face")
                self.detector_path = download_model(info)

            self._detector = cv2.FaceDetectorYN.create(
                model=str(self.detector_path),
                config="",
                input_size=(w, h),
                score_threshold=self.score_thresh,
                nms_threshold=0.3,
                top_k=5000,
            )
            self._last_dims = (w, h)

    def detect_and_align(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect faces in frame and crop each to 512x512 canonical aligned space."""
        h, w = frame_bgr.shape[:2]
        self._ensure_detector(w, h)
        self._detector.setInputSize((w, h))
        _, raw_faces = self._detector.detect(frame_bgr)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        results = []
        for face in raw_faces:
            score = float(face[14])
            if score < self.score_thresh:
                continue

            bx, by, bw, bh = [int(v) for v in face[:4]]
            landmarks = face[4:14].reshape(5, 2).astype(np.float32)

            # Estimate similarity transform to canonical 512x512 points
            M, _ = cv2.estimateAffinePartial2D(landmarks, CANONICAL_5PTS)
            if M is None:
                continue

            inv_M = cv2.invertAffineTransform(M)
            aligned = cv2.warpAffine(
                frame_bgr,
                M,
                (512, 512),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT,
            )

            results.append(
                DetectedFace(
                    bbox=(bx, by, bw, bh),
                    landmarks=landmarks,
                    score=score,
                    affine_mat=M,
                    inv_affine_mat=inv_M,
                    aligned_crop=aligned,
                )
            )

        return results

    @staticmethod
    def blend_restored_face(
        frame_bgr: np.ndarray,
        restored_face_512: np.ndarray,
        inv_affine_mat: np.ndarray,
        fidelity_weight: float = 0.90,
    ) -> np.ndarray:
        """Paste restored 512x512 face back into the source frame with seamless feathering."""
        fh, fw = frame_bgr.shape[:2]

        # 1. Create elliptical feathered mask in 512x512 space
        face_mask = np.zeros((512, 512), dtype=np.float32)
        cv2.ellipse(face_mask, (256, 260), (180, 225), 0, 0, 360, 1.0, -1)
        face_mask = cv2.GaussianBlur(face_mask, (35, 35), 11)

        # 2. Warp restored face and mask back to full-res frame space
        warped_face = cv2.warpAffine(
            restored_face_512,
            inv_affine_mat,
            (fw, fh),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        warped_mask = cv2.warpAffine(
            face_mask,
            inv_affine_mat,
            (fw, fh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

        # 3. Soft alpha blend into frame
        alpha = np.clip(warped_mask * fidelity_weight, 0.0, 1.0)[..., None]
        blended = frame_bgr.astype(np.float32) * (1.0 - alpha) + warped_face.astype(np.float32) * alpha
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)
