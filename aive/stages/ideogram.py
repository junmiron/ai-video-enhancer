"""Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev) AI image editing for the Image tab.

Ideogram 4.6 dev is a 9.3B single-stream flow-matching DiT that edits an image from a
text instruction ("make the sky a sunset, keep everything else the same") and returns
the result at the reference image's size.  Text/reference/output tokens share one
34-layer transformer, the text encoder is Qwen3-VL-8B, sampling is 12 steps with no
classifier-free guidance, and "snapback" restores the pixels an edit did not change.

It runs in its own venv (``engines/venv_ideogram``: the ``ideogram4`` package from
github.com/ideogram-oss/ideogram4.6 + torch 2.12 + transformers 5.x + bitsandbytes) via
``engines/helpers/engine_ideogram.py``.  The weights are **gated** on Hugging Face
(accept the licence on the model page, ``hf auth login``), so install_ideogram cannot
download them unattended.

Variants (both fit a 32 GB card; the bf16 repo needs ~35 GB of weights and does not):
* ``fp8`` — ideogram-ai/Ideogram-4.6-dev-fp8, 21 GB download, weight-only float8 Linears
  (Fp8Linear: dequantized to bf16 per matmul) — default.
* ``nf4`` — ideogram-ai/Ideogram-4.6-dev-nf4, 14 GB download, bitsandbytes 4-bit — lowest VRAM.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from ..core.jobqueue import PipelineCancelled
from .ingest import popen_hidden, run_hidden
from .upscale.engine_runner import _engine_env, _helper, engine_app_dir, engine_python

log = logging.getLogger(__name__)

#: weight variants offered in the UI -> Hugging Face repo (gated)
IDEOGRAM_REPOS: dict[str, str] = {
    "fp8": "ideogram-ai/Ideogram-4.6-dev-fp8",
    "nf4": "ideogram-ai/Ideogram-4.6-dev-nf4",
}
IDEOGRAM_VARIANTS = ("fp8", "nf4")
#: default sampler preset of the model: 12 steps, no CFG (mu 1.25, std 2.25, alpha 0.25)
IDEOGRAM_PRESET = "V4_6_TURBO_12"
IDEOGRAM_STEPS = 12
#: model load + 12 steps on a 32 GB card takes ~1-3 min; allow a slow first load from disk
IDEOGRAM_TIMEOUT_S = 1800
#: prompt required only when enabled — the model edits only what the prompt asks for
IDEOGRAM_MAX_PROMPT = 2048

LICENSE_NOTE = (
    "Ideogram 4.6 Non-Commercial licence (commercial use allowed only under US$1M annual "
    "revenue; no API/hosting resale); code Apache-2.0"
)


def ideogram_weights_dir(variant: str = "fp8") -> Path:
    """Local weights folder for a variant (``<engines>/apps/ideogram/<variant>``)."""
    v = variant if variant in IDEOGRAM_REPOS else "fp8"
    return engine_app_dir("ideogram") / v


def ideogram_installed(variant: str = "fp8") -> bool:
    """True when the ideogram venv/package and the variant's weights are in place."""
    vp = engine_python("ideogram")
    if not vp.exists():
        return False
    site = vp.parent.parent / "Lib" / "site-packages"
    if not (site / "ideogram4").exists():
        return False
    w = ideogram_weights_dir(variant)
    return (w / "transformer").is_dir() and (w / "text_encoder").is_dir() and (w / "vae").is_dir()


def ideogram_hint(variant: str = "fp8") -> str:
    repo = IDEOGRAM_REPOS.get(variant, IDEOGRAM_REPOS["fp8"])
    return (
        f"Ideogram 4.6 ({variant}) is not installed. Its weights are gated on Hugging Face: "
        f"accept the licence at https://huggingface.co/{repo} , log in with `hf auth login` "
        "(or set HF_TOKEN), then run: python engines/setup_engines.py ideogram"
    )


def build_ideogram_command(
    src: Path,
    out: Path,
    prompt: str,
    variant: str = "fp8",
    steps: int = IDEOGRAM_STEPS,
    seed: int = 0,
    snapback: bool = True,
    device: str = "cuda",
) -> list[str]:
    """Command line for engines/helpers/engine_ideogram.py (separate for unit tests)."""
    cmd = [
        str(engine_python("ideogram")), "-u", str(_helper("engine_ideogram.py")),
        "--in", str(src), "--out", str(out),
        "--prompt", prompt,
        "--weights-dir", str(ideogram_weights_dir(variant)),
        "--variant", variant if variant in IDEOGRAM_REPOS else "fp8",
        "--steps", str(int(steps or IDEOGRAM_STEPS)),
        "--seed", str(int(seed)),
        "--device", device,
    ]
    if not snapback:
        cmd.append("--no-snapback")
    return cmd


def validate_ideogram_settings(prompt: str, variant: str, steps: int) -> None:
    """Raise ValueError for settings the model cannot run."""
    if not str(prompt or "").strip():
        raise ValueError(
            "Ideogram 4.6 edit needs a prompt describing the change (e.g. 'make the sky a "
            "sunset, keep everything else the same')."
        )
    if len(str(prompt)) > IDEOGRAM_MAX_PROMPT * 4:
        raise ValueError("Ideogram 4.6 prompt is too long (keep it a short edit instruction).")
    if variant not in IDEOGRAM_REPOS:
        raise ValueError(f"Unknown Ideogram variant {variant!r} (known: {', '.join(IDEOGRAM_VARIANTS)}).")
    if not (1 <= int(steps) <= 100):
        raise ValueError(f"Ideogram steps must be 1..100 (got {steps}).")


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the engine helper and its children (Windows-safe, best effort)."""
    try:
        if sys.platform == "win32":
            run_hidden(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, text=True)
        else:  # pragma: no cover
            proc.kill()
    except Exception:  # pragma: no cover - best effort
        pass


def _run_helper(
    cmd: list[str],
    control=None,
    timeout: float = IDEOGRAM_TIMEOUT_S,
    what: str = "Ideogram 4.6 edit",
    engine: str = "ideogram",
    tag: str = "ideogram",
) -> tuple[int, list[str]]:
    """Run an image-engine helper, streaming its output to the log; kill the tree on cancel/timeout.

    Returns ``(returncode, last_lines)``; raises PipelineCancelled on a cancel request.
    ``engine`` / ``tag`` pick the engine's venv cwd/env and the log prefix (shared with qwen_edit).
    """
    env = _engine_env(engine)
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time()
    proc = popen_hidden(
        cmd, cwd=str(engine_app_dir(engine)), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    lines: list[str] = []
    cancelled = False

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for line in iter(proc.stdout.readline, ""):
                line = line.rstrip()
                if not line:
                    continue
                lines.append(line)
                if len(lines) > 60:
                    del lines[0]
                if line.startswith("PROGRESS ") or line.startswith("ERROR "):
                    log.info("[%s] %s", tag, line)
                else:
                    log.debug("[%s] %s", tag, line)
        except Exception:  # pragma: no cover - pipe closed during shutdown
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    while th.is_alive():
        th.join(timeout=0.2)
        if control is not None and getattr(control, "cancelled", False) and proc.poll() is None:
            cancelled = True
            log.warning("%s cancelled by user: killing helper pid %s", what, proc.pid)
            _kill_tree(proc)
            break
        if proc.poll() is None and time.time() - t0 > timeout:
            log.error("%s timed out after %.0f s: killing helper pid %s", what, timeout, proc.pid)
            _kill_tree(proc)
            break
    rc = proc.wait()
    th.join(timeout=2.0)
    if cancelled:
        raise PipelineCancelled()
    return rc, lines


def ideogram_edit(
    frame: np.ndarray,
    prompt: str,
    variant: str = "fp8",
    steps: int = IDEOGRAM_STEPS,
    seed: int = 0,
    snapback: bool = True,
    device: str = "cuda",
    control=None,
    timeout: float = IDEOGRAM_TIMEOUT_S,
) -> np.ndarray:
    """Edit one RGB uint8 frame with Ideogram 4.6; returns RGB uint8 at the same size.

    ``control`` (ControlToken): a cancel request kills the helper process tree and raises
    PipelineCancelled (the engine is a separate process).
    """
    import cv2
    from PIL import Image

    validate_ideogram_settings(prompt, variant, steps)
    if not ideogram_installed(variant):
        raise RuntimeError(ideogram_hint(variant))

    h, w = frame.shape[:2]
    if min(h, w) < 256:
        raise ValueError(
            f"Ideogram 4.6 needs an image of at least 256 px per side (got {w}x{h}). "
            "Upscale the image first or edit a larger version."
        )
    work = Path(tempfile.mkdtemp(prefix="aive_ideogram_"))
    try:
        src = work / "in.png"
        out = work / "out.png"
        Image.fromarray(np.ascontiguousarray(frame)).save(src)
        cmd = build_ideogram_command(
            src, out, prompt, variant=variant, steps=steps, seed=seed, snapback=snapback, device=device
        )
        log.info(
            "Ideogram 4.6 edit (%s, %d steps, seed %d, snapback %s): %s",
            variant, int(steps), int(seed), "on" if snapback else "off", str(prompt)[:160],
        )
        t0 = time.time()
        rc, lines = _run_helper(cmd, control=control, timeout=timeout)
        if rc != 0 or not out.exists():
            tail = " | ".join(lines[-8:]) or "no output image"
            raise RuntimeError(f"Ideogram edit failed (rc={rc}): {tail}")

        result = np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)
        if result.shape[0] != h or result.shape[1] != w:
            result = cv2.resize(result, (w, h), interpolation=cv2.INTER_AREA)
        log.info("Ideogram 4.6 edit done in %.0f s (%dx%d)", time.time() - t0, w, h)
        return result
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)


# -- Ideogram 4.6 Outpaint LoRA (widescreen "ideogram_outpaint" mode, images) ----------------------
#: ausboss/Ideogram-4.6-Dev-Outpaint-LoRA — a rank-32 adapter of Ideogram 4.6 Dev that paints the
#: flat-gray padding of a canvas with more of the scene (the original pixels are put back).
IDEOGRAM_OUTPAINT_HF = "ausboss/Ideogram-4.6-Dev-Outpaint-LoRA"
IDEOGRAM_OUTPAINT_LORA = "ideogram-4.6-dev-outpaint.safetensors"
IDEOGRAM_OUTPAINT_STRENGTH = 0.5
#: the trigger instruction the LoRA was trained on (always first; an optional sentence may follow)
IDEOGRAM_OUTPAINT_PROMPT = (
    "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, "
    "keeping the existing picture unchanged."
)


def ideogram_outpaint_lora() -> Path:
    """Path of the Outpaint LoRA safetensors (``<engines>/apps/ideogram/loras/outpaint``)."""
    return engine_app_dir("ideogram") / "loras" / "outpaint" / IDEOGRAM_OUTPAINT_LORA


def ideogram_outpaint_hint() -> str:
    return (
        f"Ideogram 4.6 outpaint needs the Outpaint LoRA ({IDEOGRAM_OUTPAINT_LORA}, from "
        f"https://huggingface.co/{IDEOGRAM_OUTPAINT_HF}). Run: python engines/setup_engines.py ideogram"
    )


def build_outpaint_command(
    canvas: Path,
    out: Path,
    mask: Path,
    prompt: str,
    variant: str = "fp8",
    steps: int = IDEOGRAM_STEPS,
    seed: int = 0,
    strength: float = IDEOGRAM_OUTPAINT_STRENGTH,
    device: str = "cuda",
    lora: Path | None = None,
) -> list[str]:
    """Command line for the helper's outpaint (LoRA + mask Snapback) mode (separate for tests)."""
    return [
        str(engine_python("ideogram")), "-u", str(_helper("engine_ideogram.py")),
        "--in", str(canvas), "--out", str(out),
        "--prompt", prompt,
        "--weights-dir", str(ideogram_weights_dir(variant)),
        "--variant", variant if variant in IDEOGRAM_REPOS else "fp8",
        "--steps", str(int(steps or IDEOGRAM_STEPS)),
        "--seed", str(int(seed)),
        "--device", device,
        "--lora", str(lora or ideogram_outpaint_lora()),
        "--lora-strength", f"{float(strength):g}",
        "--outpaint-mask", str(mask),
        "--no-snapback",
    ]


def ideogram_outpaint_edit(
    canvas: np.ndarray,
    mask: np.ndarray,
    prompt: str,
    variant: str = "fp8",
    steps: int = IDEOGRAM_STEPS,
    seed: int = 0,
    strength: float = IDEOGRAM_OUTPAINT_STRENGTH,
    device: str = "cuda",
    control=None,
    timeout: float = IDEOGRAM_TIMEOUT_S,
) -> np.ndarray:
    """Paint the gray padding of ``canvas`` with the Outpaint LoRA; returns RGB uint8 canvas-size.

    ``canvas``: the source image placed on a flat #808080 canvas (the reference image);
    ``mask``: uint8, 255 = the padding to paint, 0 = the source (Snapback restores those pixels).
    """
    import cv2
    from PIL import Image

    if not str(prompt or "").strip():
        raise ValueError("Ideogram 4.6 outpaint needs the prompt (the LoRA's trigger instruction).")
    if not ideogram_installed(variant):
        raise RuntimeError(ideogram_hint(variant))
    lora = ideogram_outpaint_lora()
    if not lora.is_file():
        raise RuntimeError(ideogram_outpaint_hint())
    ch, cw = canvas.shape[:2]
    if min(ch, cw) < 256:
        raise ValueError(f"Ideogram 4.6 outpaint canvas must be at least 256 px per side (got {cw}x{ch}).")
    if mask.shape[:2] != (ch, cw):
        raise ValueError(f"outpaint mask {mask.shape[1]}x{mask.shape[0]} does not match the canvas {cw}x{ch}")

    work = Path(tempfile.mkdtemp(prefix="aive_ideo_outpaint_"))
    try:
        src = work / "canvas.png"
        msk = work / "mask.png"
        out = work / "out.png"
        Image.fromarray(np.ascontiguousarray(canvas)).save(src)
        Image.fromarray(np.ascontiguousarray(mask)).convert("L").save(msk)
        cmd = build_outpaint_command(
            src, out, msk, prompt, variant=variant, steps=steps, seed=seed, strength=strength,
            device=device, lora=lora,
        )
        log.info(
            "Ideogram 4.6 outpaint (%s, %d steps, seed %d, LoRA strength %.2f, canvas %dx%d): %s",
            variant, int(steps), int(seed), float(strength), cw, ch, str(prompt)[:200],
        )
        t0 = time.time()
        rc, lines = _run_helper(cmd, control=control, timeout=timeout, what="Ideogram 4.6 outpaint")
        if rc != 0 or not out.exists():
            tail = " | ".join(lines[-8:]) or "no output image"
            raise RuntimeError(f"Ideogram outpaint failed (rc={rc}): {tail}")

        result = np.asarray(Image.open(out).convert("RGB"), dtype=np.uint8)
        if result.shape[:2] != (ch, cw):
            result = cv2.resize(result, (cw, ch), interpolation=cv2.INTER_AREA)
        log.info("Ideogram 4.6 outpaint done in %.0f s (%dx%d)", time.time() - t0, cw, ch)
        return result
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
