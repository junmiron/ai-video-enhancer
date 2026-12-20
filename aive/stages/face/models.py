"""Face restoration model definitions and unified execution wrappers.

Two real architectures are vendored under :mod:`._upstream` and their official
checkpoints load **strictly** (every arch key must be present — a mismatch
raises instead of silently running an untrained network):

* ``codeformer`` — CodeFormer (NeurIPS 2022), discrete codebook lookup
  transformer. Checkpoint: ``codeformer.pth``. It has a native fidelity knob
  ``w`` (0 = maximum prior / restoration, 1 = closest to the input).
* ``gfp_transformer`` — GFPGAN v1.4 (CVPR 2021) clean StyleGAN2 decoder with
  spatial-feature-transform modulation. Checkpoint: ``GFPGANv1.4.pth``. It has
  no native strength knob, so strength is a linear blend with the input.

Both models consume aligned 512x512 crops normalised to [-1, 1] and return
images in [-1, 1].

``fidelity`` is the restoration strength in [0, 1]: 1.0 = full model output,
0.0 = the untouched input face.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)

FACE_MODELS = (
    "codeformer",
    "gfp_transformer",
)


@dataclass(frozen=True)
class FaceModelSpec:
    """Static properties of a face restoration model family."""

    name: str
    target_dim: int = 512
    min_vram_gb: int = 4
    architecture_type: str = "codebook"  # codebook | stylegan2


FACE_SPECS: dict[str, FaceModelSpec] = {
    "codeformer": FaceModelSpec(
        name="codeformer", target_dim=512, min_vram_gb=4, architecture_type="codebook"
    ),
    "gfp_transformer": FaceModelSpec(
        name="gfp_transformer", target_dim=512, min_vram_gb=4, architecture_type="stylegan2"
    ),
}


def spec_for_face(name: str) -> FaceModelSpec:
    if name not in FACE_SPECS:
        raise ValueError(f"Unknown face restoration model '{name}'. Known: {list(FACE_SPECS)}")
    return FACE_SPECS[name]


def build_face_model(name: str) -> nn.Module:
    """Construct the (CPU, fp32) architecture for ``name`` without weights."""
    if name == "codeformer":
        from ._upstream.codeformer_arch import CodeFormer

        return CodeFormer()
    if name == "gfp_transformer":
        from ._upstream.gfpganv1_clean_arch import GFPGANv1Clean

        # Flags match the official GFPGANv1.4 checkpoint layout (285 keys):
        # channel_multiplier=2 + sft_half=True + different_w=True (verified by
        # tests/test_face_restoration.py against the cached checkpoint).
        return GFPGANv1Clean(
            out_size=512,
            num_style_feat=512,
            channel_multiplier=2,
            narrow=1,
            sft_half=True,
            different_w=True,
        )
    raise ValueError(f"Unknown face restoration model '{name}'. Known: {list(FACE_SPECS)}")


def load_face_state_dict(weights_path: str | Path) -> dict:
    """Load an official face-restoration checkpoint (plain state dict of tensors)."""
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("state_dict", "params", "params_ema", "model"):
            inner = state.get(key)
            if isinstance(inner, dict) and any(hasattr(v, "shape") for v in list(inner.values())[:1]):
                return dict(inner)
        return dict(state)
    raise TypeError(f"Unexpected face-restoration checkpoint container: {type(state)!r}")


def apply_face_state(model: nn.Module, state: dict) -> None:
    """Load a checkpoint into the arch, refusing to run with missing weights."""
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        sample = ", ".join(result.missing_keys[:6])
        raise RuntimeError(
            f"Face-restoration weights do not match the arch: "
            f"{len(result.missing_keys)} missing key(s), e.g. {sample}"
        )
    if result.unexpected_keys:
        log.debug("Face-restoration checkpoint has %d unused key(s), e.g. %s",
                  len(result.unexpected_keys), ", ".join(result.unexpected_keys[:4]))


class FaceRestorationRunner:
    """Loads one vendored face-restoration model and runs it on 512x512 crops."""

    def __init__(self, model_name: str, weights_path: str | Path | None = None, device: str = "cuda"):
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self.spec = spec_for_face(model_name)
        self.weights_path = weights_path
        self._model: nn.Module | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Initialise the architecture and load weights (fails on key mismatch)."""
        log.info("Loading face restoration model '%s' on %s", self.model_name, self.device)
        if not self.weights_path or not Path(self.weights_path).is_file():
            raise FileNotFoundError(
                f"Face model '{self.model_name}': weights file not found ({self.weights_path!r}). "
                "Refusing to run with initialised (untrained) weights."
            )
        model = build_face_model(self.model_name)
        state = load_face_state_dict(self.weights_path)
        apply_face_state(model, state)
        del state
        log.info("Loaded %s weights from %s", self.model_name, Path(self.weights_path).name)

        self._model = model.to(self.device).eval()

    def __call__(self, face_bgr_512: np.ndarray, fidelity: float = 0.9) -> np.ndarray:
        """Enhance one aligned 512x512 BGR face crop.

        ``fidelity`` is the restoration strength: 1.0 = full model output,
        lower values move back toward the untouched input.
        """
        if self._model is None:
            raise RuntimeError("FaceRestorationRunner has been unloaded")
        strength = float(np.clip(fidelity, 0.0, 1.0))

        rgb = cv2.cvtColor(face_bgr_512, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        x = x / 127.5 - 1.0  # [0, 255] -> [-1, 1]

        with torch.no_grad():
            if self.model_name == "codeformer":
                # Native knob: w=0 -> maximum prior/restoration, w=1 -> closest to input.
                out, _logits, _lq = self._model(x, w=1.0 - strength)
            else:
                # GFPGAN has no strength knob.
                out, _rgbs = self._model(x, return_rgb=False, randomize_noise=False)
            if strength < 1.0:
                # Both models still transform the face at their "closest to input"
                # setting, so blend back toward the untouched input explicitly:
                # strength 0.0 == exact input, 1.0 == full model output.
                out = out * strength + x * (1.0 - strength)

        out = out.clamp(-1.0, 1.0).squeeze(0).float().cpu().numpy()
        out_rgb = np.clip(np.round((out + 1.0) * 127.5), 0, 255).astype(np.uint8).transpose(1, 2, 0)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def unload(self) -> None:
        """Drop GPU tensors to reclaim VRAM."""
        if self._model is not None:
            self._model.to("cpu")
            del self._model
            self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
