"""Face restoration stage tests.

The architectures are vendored upstream code (CodeFormer / GFPGANv1Clean) — the
critical guard is that the official checkpoints load *strictly*: a key mismatch
must raise instead of silently running an untrained network (the bug this
module was rewritten to prevent).  Checkpoint tests skip when the official
weights are not in the local cache so the suite stays offline-runnable.
"""
import numpy as np
import pytest
import cv2
import torch

from aive.stages.face import (
    FACE_MODELS,
    FaceAligner,
    FaceRestorationRunner,
    FaceStage,
    spec_for_face,
)
from aive.stages.face import models as face_models
from aive.core.orchestrator import PipelineConfig, StageContext, build_stage_chain


def _cached_face_weights(name: str):
    """Path to a cached official checkpoint for ``name``, or None (no download)."""
    from aive.config import model_cache_dir
    from aive.models.registry import get_model

    info = get_model(name, task="face")
    base = model_cache_dir() / info.name / info.version
    if not base.is_dir():
        return None
    files = [p for p in base.iterdir() if p.suffix.lower() in (".pth", ".ckpt", ".pt", ".safetensors")]
    return files[0] if files else None


def _synthetic_face_frame(h: int = 400, w: int = 400) -> np.ndarray:
    frame = np.full((h, w, 3), 200, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    cv2.ellipse(frame, (cx, cy), (80, 110), 0, 0, 360, (180, 210, 240), -1)
    cv2.circle(frame, (cx - 30, cy - 20), 8, (50, 50, 50), -1)
    cv2.circle(frame, (cx + 30, cy - 20), 8, (50, 50, 50), -1)
    cv2.circle(frame, (cx, cy + 10), 5, (100, 100, 100), -1)
    cv2.ellipse(frame, (cx, cy + 50), (25, 10), 0, 0, 180, (50, 50, 200), 3)
    return frame


# -- registry ------------------------------------------------------------------


def test_face_models_registered():
    assert set(FACE_MODELS) == {"codeformer", "gfp_transformer"}
    for name in FACE_MODELS:
        spec = spec_for_face(name)
        assert spec.target_dim == 512


def test_face_registry_matches_manifest():
    """Every selectable face model has a manifest entry, and the manifest does
    not advertise face models without an implementation."""
    from aive.models.registry import list_models

    manifest_face = {m.name for m in list_models(task="face")}
    assert set(FACE_MODELS) <= manifest_face
    assert "face_yunet" in manifest_face  # detector, not a restorer
    for removed in ("restoreformer_plusplus", "pgtformer", "dmdnet", "difface",
                    "diffbir_face", "instantir_face", "supir_face"):
        assert removed not in manifest_face


def test_default_face_model_is_selectable():
    cfg = PipelineConfig(face_enabled=True)
    assert cfg.face_model in FACE_MODELS
    face_cfg = cfg.face_config()
    assert face_cfg is not None and face_cfg.model in FACE_MODELS


# -- detector / blending --------------------------------------------------------


def test_face_aligner_and_inverse_blend():
    aligner = FaceAligner(score_thresh=0.2)
    frame = _synthetic_face_frame()

    faces = aligner.detect_and_align(frame)
    assert len(faces) == 1
    face0 = faces[0]
    assert face0.aligned_crop.shape == (512, 512, 3)

    # Inverse blending
    enhanced = np.full((512, 512, 3), 220, dtype=np.uint8)
    restored_frame = FaceAligner.blend_restored_face(frame, enhanced, face0.inv_affine_mat, fidelity_weight=0.90)
    assert restored_frame.shape == (400, 400, 3)
    # The center face region should be influenced by enhanced values
    assert restored_frame[200, 200, 0] > frame[200, 200, 0]


# -- architectures / weight loading ---------------------------------------------


def test_face_loader_rejects_mismatched_weights():
    """A checkpoint that does not match the arch must raise, never run untrained."""
    model = face_models.build_face_model("gfp_transformer")
    with pytest.raises(RuntimeError, match="missing key"):
        face_models.apply_face_state(model, {"not_a_real_key.weight": torch.zeros(1)})


def test_face_runner_refuses_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        FaceRestorationRunner("codeformer", weights_path=None)
    with pytest.raises(FileNotFoundError):
        FaceRestorationRunner("codeformer", weights_path=tmp_path / "nope.pth")


@pytest.mark.parametrize("name", list(FACE_MODELS))
def test_cached_checkpoint_loads_strictly(name):
    """Official checkpoint must match the vendored arch key-for-key (0 missing)."""
    weights = _cached_face_weights(name)
    if weights is None:
        pytest.skip(f"{name} checkpoint not in local cache")

    model = face_models.build_face_model(name)
    state = face_models.load_face_state_dict(weights)
    arch_keys = set(model.state_dict().keys())
    ckpt_keys = set(state.keys())
    assert arch_keys == ckpt_keys, (
        f"{name}: missing={sorted(arch_keys - ckpt_keys)[:5]} "
        f"unexpected={sorted(ckpt_keys - arch_keys)[:5]}"
    )
    face_models.apply_face_state(model, state)  # must not raise


@pytest.mark.parametrize("name", list(FACE_MODELS))
def test_runner_with_cached_checkpoint(name):
    weights = _cached_face_weights(name)
    if weights is None:
        pytest.skip(f"{name} checkpoint not in local cache")

    runner = FaceRestorationRunner(name, weights_path=weights, device="cpu")
    crop = np.full((512, 512, 3), 128, dtype=np.uint8)
    out = runner(crop, fidelity=0.9)
    assert out.shape == (512, 512, 3) and out.dtype == np.uint8
    runner.unload()


# -- runner semantics (stub arch, no weights/GPU) --------------------------------


class _StubArch(torch.nn.Module):
    """Records the fidelity knob it receives and returns a constant mid-gray image."""

    def __init__(self, arity: int):
        super().__init__()
        self.arity = arity
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.seen_kwargs: list[dict] = []

    def forward(self, x, **kwargs):
        self.seen_kwargs.append(kwargs)
        out = torch.zeros_like(x)  # mid-gray in [-1, 1] space
        if self.arity == 3:
            return out, None, None
        return out, None


def _stub_runner(monkeypatch, tmp_path, name: str, arity: int):
    weights = tmp_path / f"{name}.pth"
    torch.save({"p": torch.zeros(1)}, weights)
    monkeypatch.setattr(face_models, "build_face_model", lambda _n: _StubArch(arity))
    return FaceRestorationRunner(name, weights_path=weights, device="cpu")


def test_codeformer_runner_maps_strength_to_native_w(monkeypatch, tmp_path):
    runner = _stub_runner(monkeypatch, tmp_path, "codeformer", arity=3)
    crop = np.full((512, 512, 3), 255, dtype=np.uint8)  # white -> +1 in [-1,1]

    out_full = runner(crop, fidelity=1.0)
    assert runner._model.seen_kwargs[-1]["w"] == pytest.approx(0.0)
    assert out_full.shape == (512, 512, 3) and out_full.dtype == np.uint8
    assert out_full.mean() == pytest.approx(127.5, abs=2.0)  # full model output (gray)

    out_zero = runner(crop, fidelity=0.0)
    assert runner._model.seen_kwargs[-1]["w"] == pytest.approx(1.0)
    assert out_zero.mean() == pytest.approx(255.0, abs=2.0)  # strength 0 == untouched input


def test_gfpgan_runner_blends_strength_toward_input(monkeypatch, tmp_path):
    runner = _stub_runner(monkeypatch, tmp_path, "gfp_transformer", arity=2)
    crop = np.full((512, 512, 3), 255, dtype=np.uint8)  # white

    out_full = runner(crop, fidelity=1.0)  # model output only (gray)
    assert runner._model.seen_kwargs[-1].get("randomize_noise") is False
    assert out_full.mean() == pytest.approx(127.5, abs=2.0)

    out_half = runner(crop, fidelity=0.5)  # half model (gray) + half input (white)
    assert out_half.mean() == pytest.approx(191.25, abs=3.0)


# -- stage wiring -----------------------------------------------------------------


def test_face_stage_in_pipeline(monkeypatch):
    cfg = PipelineConfig(
        face_enabled=True,
        face_model="codeformer",
        face_fidelity=0.90,
        face_detection_threshold=0.20,
    )
    stages = build_stage_chain(cfg)
    stage_names = [getattr(s, "name", "") for s in stages]
    assert "face" in stage_names

    face_stage = [s for s in stages if getattr(s, "name", "") == "face"][0]
    ctx = StageContext(width=400, height=400, fps="30/1")

    seen = {}

    class _FakeRunner:
        def __call__(self, crop, fidelity=0.9):
            seen["fidelity"] = fidelity
            return crop.copy()

    monkeypatch.setattr(face_stage, "_get_runner", lambda: _FakeRunner())

    frame = _synthetic_face_frame()
    out_frames = list(face_stage.process(iter([frame]), ctx))
    assert len(out_frames) == 1
    assert out_frames[0].shape == (400, 400, 3)
    assert face_stage.faces_restored >= 1
    assert seen["fidelity"] == pytest.approx(0.90)
    face_stage.unload()
