"""Temporal-stable face restoration workflow (pre-clean, anchor blend, temporal smooth):
helpers, stage behaviour with fake aligner/runner, settings plumbing and UI — while the
classic per-frame restore stays the default."""
from __future__ import annotations

import numpy as np
import pytest

from aive.stages.face.stage import FaceConfig, FaceStage, _bbox_iou, _temporal_weight


def test_face_config_defaults_keep_classic_restore():
    cfg = FaceConfig()
    assert cfg.temporal_flow is False
    assert (cfg.temporal_smooth, cfg.anchor_blend, cfg.preclean) == (0.35, 0.15, 1.0)


def test_bbox_iou_and_temporal_weight():
    assert _bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert _bbox_iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0
    assert _bbox_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)

    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    assert _temporal_weight(a, a, 0.35) == pytest.approx(0.35)  # no motion -> full strength
    moved = np.clip(a.astype(np.int16) + 30, 0, 255).astype(np.uint8)  # ~12% change
    assert _temporal_weight(a, moved, 0.35) < 0.05
    assert _temporal_weight(a, a, 0.0) == 0.0
    assert _temporal_weight(a, a, 5.0) == pytest.approx(0.85)  # clamped


class _FakeFace:
    def __init__(self, bbox, crop, inv=None):
        self.bbox = bbox
        self.landmarks = np.zeros((5, 2), dtype=np.float32)
        self.score = 0.99
        self.affine_mat = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        self.inv_affine_mat = np.eye(2, 3, dtype=np.float32) if inv is None else inv
        self.aligned_crop = crop


class _FakeAligner:
    def __init__(self, faces_per_frame):
        self._faces = faces_per_frame

    def detect_and_align(self, frame):
        return self._faces.pop(0)


class _FakeRunner:
    """Adds a constant offset to the input crop (simulating per-frame model variation)."""

    def __init__(self, offset=20):
        self.offset = offset

    def __call__(self, crop, fidelity=0.9):
        return np.clip(crop.astype(np.int16) + self.offset, 0, 255).astype(np.uint8)


def _frames_with_face(values):
    """4 frames 512x512 (dark), each with one face whose aligned crop is a constant value."""
    faces = [[_FakeFace((10, 10, 100, 100), np.full((512, 512, 3), v, dtype=np.uint8))] for v in values]
    frames = [np.full((512, 512, 3), 10, dtype=np.uint8) for _ in values]
    return frames, faces


def _center_values(out_frames):
    return [int(f[256, 256, 0]) for f in out_frames]


def test_face_stage_classic_vs_temporal_workflow():
    values = [100, 110, 120, 130]

    def run(cfg):
        frames, faces = _frames_with_face(values)
        stage = FaceStage(cfg)
        stage._get_aligner = lambda: _FakeAligner(faces)
        stage._get_runner = lambda: _FakeRunner(offset=20)
        out = list(stage.process(iter(frames), ctx=None))
        return _center_values(out), stage.faces_restored

    classic, n_classic = run(FaceConfig(enabled=True))
    assert classic == [120, 130, 140, 150]  # per-frame restore: every frame jumps by 10
    assert n_classic == 4

    # temporal workflow: smooth pulls each frame toward the previous restored face
    temporal, n_temp = run(FaceConfig(enabled=True, temporal_flow=True, temporal_smooth=0.6,
                                      anchor_blend=0.0, preclean=0.0))
    assert n_temp == 4
    assert temporal[0] == 120
    assert 120 < temporal[1] < 130
    assert 120 < temporal[2] < 140
    # frame-to-frame jump is smaller than in the classic path
    jumps_classic = [b - a for a, b in zip(classic, classic[1:])]
    jumps_temporal = [b - a for a, b in zip(temporal, temporal[1:])]
    assert sum(jumps_temporal) < sum(jumps_classic)

    # anchor blend pulls the restored face toward the un-restored crop (value - 20 vs +20)
    anchored, _ = run(FaceConfig(enabled=True, temporal_flow=True, temporal_smooth=0.0,
                                 anchor_blend=0.4, preclean=0.0))
    assert anchored[0] == 112  # 120*0.6 + 100*0.4 = 112


def test_face_stage_temporal_needs_same_face():
    """A different face (no bbox overlap) gets no temporal blending."""
    frames, faces = _frames_with_face([100, 110])
    faces[1][0].bbox = (300, 300, 100, 100)  # jumped far away: not the same track
    stage = FaceStage(FaceConfig(enabled=True, temporal_flow=True, temporal_smooth=0.8,
                                 anchor_blend=0.0, preclean=0.0))
    stage._get_aligner = lambda: _FakeAligner(faces)
    stage._get_runner = lambda: _FakeRunner(offset=20)
    out = list(stage.process(iter(frames), ctx=None))
    assert _center_values(out) == [120, 130]


def test_pipeline_face_config_temporal_and_fingerprint():
    from aive.config import Settings
    from aive.core.orchestrator import PipelineConfig

    assert PipelineConfig(face_enabled=True).face_config().temporal_flow is False
    fc = PipelineConfig(face_enabled=True, face_temporal_flow=True, face_temporal_smooth=0.5,
                        face_anchor_blend=0.2, face_preclean=1.5).face_config()
    assert fc.temporal_flow is True and fc.temporal_smooth == 0.5
    assert fc.anchor_blend == 0.2 and fc.preclean == 1.5
    # the optimized end-to-end flow switches the face stage to the temporal workflow
    assert PipelineConfig(face_enabled=True, optimized_flow=True).face_config().temporal_flow is True
    # disabled face stage -> None regardless
    assert PipelineConfig(face_enabled=False, face_temporal_flow=True, optimized_flow=True).face_config() is None
    # zero values survive the settings round trip (0 = piece off, not "use default")
    s = Settings(face_enabled=True, face_temporal_flow=True, face_temporal_smooth=0.0,
                 face_anchor_blend=0.0, face_preclean=0.0)
    fc = PipelineConfig.from_settings(s).face_config()
    assert (fc.temporal_smooth, fc.anchor_blend, fc.preclean) == (0.0, 0.0, 0.0)
    # face workflow parameters are part of the content fingerprint
    a = PipelineConfig(face_enabled=True, face_temporal_flow=True, face_temporal_smooth=0.3).content_fingerprint()
    b = PipelineConfig(face_enabled=True, face_temporal_flow=True, face_temporal_smooth=0.5).content_fingerprint()
    assert a != b


def test_optimized_preset_enables_face_temporal_workflow():
    from aive.ui.presets import PRESETS

    f = PRESETS["optimized"]["fields"]
    assert f["face_temporal_flow"] is True
    assert f["face_temporal_smooth"] == 0.35 and f["face_anchor_blend"] == 0.15 and f["face_preclean"] == 1.0
    assert "face_enabled" not in f  # the preset does not turn face restoration on by itself


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_ui_face_temporal_controls(qapp):
    from aive.config import Settings
    from aive.ui.pages.settings_page import SettingsPage

    page = SettingsPage()
    assert page.face_temporal_cb.isChecked() is False
    # the temporal controls are only usable while AI face restoration is enabled
    assert page.face_temporal_cb.isEnabled() is False and page.face_smooth_spin.isEnabled() is False
    page.face_cb.setChecked(True)
    assert page.face_temporal_cb.isEnabled() is True and page.face_smooth_spin.isEnabled() is True
    page.face_cb.setChecked(False)
    assert page.face_temporal_cb.isEnabled() is False
    # the optimized flow mirrors the face temporal switch
    page.opt_flow_cb.setChecked(True)
    assert page.face_temporal_cb.isChecked() is True
    page.face_temporal_cb.setChecked(False)
    page.face_smooth_spin.setValue(0.0)
    page.face_anchor_spin.setValue(0.0)
    page.face_preclean_spin.setValue(0.0)
    data = page.collect()
    assert data["face_temporal_flow"] is False
    assert (data["face_temporal_smooth"], data["face_anchor_blend"], data["face_preclean"]) == (0.0, 0.0, 0.0)
    # load restores zero values (not the defaults) and non-zero ones
    page.load(Settings(face_enabled=True, face_temporal_flow=True, face_temporal_smooth=0.0,
                       face_anchor_blend=0.25, face_preclean=1.5))
    assert page.face_temporal_cb.isChecked() is True
    assert page.face_smooth_spin.value() == 0.0 and page.face_anchor_spin.value() == pytest.approx(0.25)
    assert page.face_preclean_spin.value() == pytest.approx(1.5)
    data = page.collect()
    assert data["face_temporal_flow"] is True and data["face_anchor_blend"] == pytest.approx(0.25)
    page.deleteLater()
