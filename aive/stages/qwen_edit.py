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

# -- fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA (camera-view control) ----------------------------
#: 96 camera poses = 8 azimuths x 4 elevations x 3 distances; prompt format is fixed:
#: "<sks> <azimuth> <elevation> <distance>" (the card: "use the exact prompt format, <sks> is essential")
QWEN_ANGLES_HF = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
QWEN_ANGLES_LORA = "qwen-image-edit-2511-multiple-angles-lora.safetensors"  # 295 MB, rank 16, BF16
QWEN_ANGLES_TRIGGER = "<sks>"
QWEN_ANGLES_STRENGTH = 0.9  # the card: 0.8-1.0, start with 0.9
QWEN_ANGLES_AZIMUTHS = (
    "front view", "front-right quarter view", "right side view", "back-right quarter view",
    "back view", "back-left quarter view", "left side view", "front-left quarter view",
)
QWEN_ANGLES_ELEVATIONS = ("low-angle shot", "eye-level shot", "elevated shot", "high-angle shot")
QWEN_ANGLES_DISTANCES = ("close-up", "medium shot", "wide shot")


def qwen_angles_lora() -> Path:
    """Path of the Multiple Angles LoRA (``<engines>/apps/qwen/loras``)."""
    return engine_app_dir("qwen") / "loras" / QWEN_ANGLES_LORA


def qwen_angles_installed() -> bool:
    """True when the qwen engine and the Multiple Angles LoRA file are in place."""
    return qwen_edit_installed() and qwen_angles_lora().is_file()


def qwen_angles_hint() -> str:
    return (
        f"Qwen-Image-Edit-2511 Multiple Angles needs the LoRA ({QWEN_ANGLES_LORA}, from "
        f"https://huggingface.co/{QWEN_ANGLES_HF}). Run: python engines/setup_engines.py qwen"
    )


def qwen_angles_prompt(azimuth: str = "front view", elevation: str = "eye-level shot",
                       distance: str = "medium shot") -> str:
    """The LoRA's fixed prompt: ``<sks> <azimuth> <elevation> <distance>`` (ordered descriptors)."""
    a = str(azimuth or "").strip()
    e = str(elevation or "").strip()
    d = str(distance or "").strip()
    if a not in QWEN_ANGLES_AZIMUTHS:
        raise ValueError(f"Unknown azimuth {azimuth!r} (known: {', '.join(QWEN_ANGLES_AZIMUTHS)}).")
    if e not in QWEN_ANGLES_ELEVATIONS:
        raise ValueError(f"Unknown elevation {elevation!r} (known: {', '.join(QWEN_ANGLES_ELEVATIONS)}).")
    if d not in QWEN_ANGLES_DISTANCES:
        raise ValueError(f"Unknown distance {distance!r} (known: {', '.join(QWEN_ANGLES_DISTANCES)}).")
    return f"{QWEN_ANGLES_TRIGGER} {a} {e} {d}"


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
    lora: Path | None = None,
    lora_strength: float = QWEN_ANGLES_STRENGTH,
) -> list[str]:
    """Command line for engines/helpers/engine_qwen_edit.py (separate for unit tests)."""
    cmd = [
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
    if lora is not None:
        cmd += ["--lora", str(lora), "--lora-strength", f"{float(lora_strength):g}"]
    return cmd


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
    lora: Path | None = None,
    lora_strength: float = QWEN_ANGLES_STRENGTH,
) -> np.ndarray:
    """Edit one RGB uint8 frame with Qwen-Image-Edit-2511; returns RGB uint8 at the same size.

    ``lora`` / ``lora_strength``: optional LoRA safetensors attached to the transformer (the
    Multiple Angles LoRA: 0.8-1.0, default 0.9).  ``control`` (ControlToken): a cancel request
    kills the helper process tree and raises PipelineCancelled (the engine is a separate process).
    """
    import cv2
    from PIL import Image

    validate_qwen_edit_settings(prompt, steps, guidance)
    if not qwen_edit_installed():
        raise RuntimeError(qwen_edit_hint())
    if lora is not None and not Path(lora).is_file():
        raise RuntimeError(qwen_angles_hint())

    h, w = frame.shape[:2]
    work = Path(tempfile.mkdtemp(prefix="aive_qwen_edit_"))
    try:
        src = work / "in.png"
        out = work / "out.png"
        Image.fromarray(np.ascontiguousarray(frame)).save(src)
        cmd = build_qwen_edit_command(
            src, out, prompt, steps=steps, seed=seed, guidance=guidance, quant=quant, device=device,
            lora=lora, lora_strength=lora_strength,
        )
        log.info(
            "Qwen-Image-Edit-2511 (%s, %d steps, seed %d, guidance %g%s): %s",
            quant, int(steps), int(seed), float(guidance),
            f", LoRA {Path(lora).name} @{float(lora_strength):g}" if lora is not None else "",
            str(prompt)[:160],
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
