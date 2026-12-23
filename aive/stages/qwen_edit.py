"""Qwen-Image-Edit-2511 (Qwen/Qwen-Image-Edit-2511, Apache-2.0) AI image editing for the Image tab.

Qwen-Image-Edit-2511 is a 20B MMDiT image-editing model (Qwen-Image family, edit-2511 improved
over 2509: less image drift, better character consistency, built-in community LoRAs) with a
Qwen2.5-VL-7B text encoder.  It edits an image from a text instruction and returns the result
at the input image's size; generation follows the model card: 40 steps, ``true_cfg_scale`` 4.0,
``guidance_scale`` 1.0, negative prompt ``" "``.

It runs in its own venv (``engines/venv_qwen``: torch 2.12 + diffusers 0.43
``QwenImageEditPlusPipeline`` + bitsandbytes) via ``engines/helpers/engine_qwen_edit.py``.
The BF16 weights are 57.7 GB (transformer 40.9 GB + text encoder 16.6 GB), so the helper
quantizes the transformer to 4-bit NF4 with bitsandbytes and runs the components one at a
time on the GPU (``enable_model_cpu_offload``).  The weights are public (Apache-2.0) — no
licence gate, no token.
"""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

import numpy as np

from .ideogram import _run_helper
from .upscale.engine_runner import _helper, engine_app_dir, engine_python

log = logging.getLogger(__name__)

QWEN_EDIT_HF = "Qwen/Qwen-Image-Edit-2511"
#: the model card's sampler settings
QWEN_EDIT_STEPS = 40
QWEN_EDIT_GUIDANCE = 4.0
#: transformer quantization: nf4 (bitsandbytes 4-bit, fits 32 GB) or bf16 (41 GB transformer)
QWEN_EDIT_QUANTS = ("nf4", "bf16")
QWEN_EDIT_QUANT = "nf4"
QWEN_EDIT_TIMEOUT_S = 1800
QWEN_EDIT_MAX_PROMPT = 2048

LICENSE_NOTE = "Apache-2.0 (Qwen-Image-Edit-2511)"


def qwen_edit_weights_dir() -> Path:
    """Local weights folder (``<engines>/apps/qwen/weights``, diffusers layout)."""
    return engine_app_dir("qwen") / "weights"


def qwen_edit_installed() -> bool:
    """True when the qwen venv (diffusers) and the Qwen-Image-Edit-2511 weights are in place."""
    vp = engine_python("qwen")
    if not vp.exists():
        return False
    site = vp.parent.parent / "Lib" / "site-packages"
    if not (site / "diffusers").exists():
        return False
    w = qwen_edit_weights_dir()
    return (
        (w / "model_index.json").is_file()
        and (w / "transformer" / "config.json").is_file()
        and (
            (w / "text_encoder" / "model.safetensors.index.json").is_file()
            or (w / "text_encoder" / "model.safetensors").is_file()
        )
        and any((w / "text_encoder").glob("model*.safetensors"))
        and (w / "vae" / "diffusion_pytorch_model.safetensors").is_file()
    )


def qwen_edit_hint() -> str:
    return (
        "Qwen-Image-Edit-2511 is not installed (Apache-2.0, public weights, ~58 GB). "
        "Run: python engines/setup_engines.py qwen"
    )


def build_qwen_edit_command(
    src: Path,
    out: Path,
    prompt: str,
    steps: int = QWEN_EDIT_STEPS,
    seed: int = 0,
    guidance: float = QWEN_EDIT_GUIDANCE,
    quant: str = QWEN_EDIT_QUANT,
    device: str = "cuda",
) -> list[str]:
    """Command line for engines/helpers/engine_qwen_edit.py (separate for unit tests)."""
    return [
        str(engine_python("qwen")), "-u", str(_helper("engine_qwen_edit.py")),
        "--in", str(src), "--out", str(out),
        "--prompt", prompt,
        "--weights-dir", str(qwen_edit_weights_dir()),
        "--steps", str(int(steps or QWEN_EDIT_STEPS)),
        "--seed", str(int(seed)),
        "--guidance", f"{float(guidance):g}",
        "--quant", quant if quant in QWEN_EDIT_QUANTS else QWEN_EDIT_QUANT,
        "--device", device,
    ]


def validate_qwen_edit_settings(prompt: str, steps: int, guidance: float) -> None:
    """Raise ValueError for settings the model cannot run."""
    if not str(prompt or "").strip():
        raise ValueError(
            "Qwen-Image-Edit-2511 needs a prompt describing the change (e.g. 'make the sky a "
            "sunset, keep everything else the same')."
        )
    if len(str(prompt)) > QWEN_EDIT_MAX_PROMPT * 4:
        raise ValueError("Qwen-Image-Edit prompt is too long (keep it a short edit instruction).")
    if not (1 <= int(steps) <= 100):
        raise ValueError(f"Qwen-Image-Edit steps must be 1..100 (got {steps}).")
    if not (1.0 <= float(guidance) <= 10.0):
        raise ValueError(f"Qwen-Image-Edit guidance (true CFG scale) must be 1.0..10.0 (got {guidance}).")


def qwen_edit(
    frame: np.ndarray,
    prompt: str,
    steps: int = QWEN_EDIT_STEPS,
    seed: int = 0,
    guidance: float = QWEN_EDIT_GUIDANCE,
    quant: str = QWEN_EDIT_QUANT,
    device: str = "cuda",
    control=None,
    timeout: float = QWEN_EDIT_TIMEOUT_S,
) -> np.ndarray:
    """Edit one RGB uint8 frame with Qwen-Image-Edit-2511; returns RGB uint8 at the same size.

    ``control`` (ControlToken): a cancel request kills the helper process tree and raises
    PipelineCancelled (the engine is a separate process).
    """
    import cv2
    from PIL import Image

    validate_qwen_edit_settings(prompt, steps, guidance)
    if not qwen_edit_installed():
        raise RuntimeError(qwen_edit_hint())

    h, w = frame.shape[:2]
    work = Path(tempfile.mkdtemp(prefix="aive_qwen_edit_"))
    try:
        src = work / "in.png"
        out = work / "out.png"
        Image.fromarray(np.ascontiguousarray(frame)).save(src)
        cmd = build_qwen_edit_command(
            src, out, prompt, steps=steps, seed=seed, guidance=guidance, quant=quant, device=device,
        )
        log.info(
            "Qwen-Image-Edit-2511 (%s, %d steps, seed %d, guidance %g): %s",
            quant, int(steps), int(seed), float(guidance), str(prompt)[:160],
        )
        t0 = time.time()
        rc, lines = _run_helper(cmd, control=control, timeout=timeout,
                                what="Qwen-Image-Edit", engine="qwen", tag="qwen")
        if rc != 0 or not out.exists():
            tail = " | ".join(lines[-8:]) or "no output image"
            raise RuntimeError(f"Qwen-Image-Edit failed (rc={rc}): {tail}")

        result = np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)
        if result.shape[0] != h or result.shape[1] != w:
            result = cv2.resize(result, (w, h), interpolation=cv2.INTER_AREA)
        log.info("Qwen-Image-Edit done in %.0f s (%dx%d)", time.time() - t0, w, h)
        return result
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
