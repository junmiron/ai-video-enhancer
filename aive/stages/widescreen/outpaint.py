"""Generative widescreen outpainting through WanGP (LTX-2.5 22B + In-Outpainting IC-LoRA).

The LTX engine lives in its own venv (``engines/venv_ltx`` with WanGP under
``engines/apps/wangp``) — the same install the ``ltx25_x2`` SR engine uses. The
clip is written to a temporary lossless video, ``engines/helpers/engine_outpaint.py``
expands it to the target aspect ratio (the source frames are the control video and
WanGP's spatial outpainting fills the new canvas with the In-Outpainting IC-LoRA,
``LTX2_OUTPAINTING_METHOD = 2``) and the frames are decoded back.

Measured on a 32 GB RTX 5090 (1280x704, LTX-2.5 22B distilled int8, 8 steps):
profile 1 (model resident) peaks at ~22.5 GiB VRAM; 49-frame windows (2 s at
24 fps) take about a minute each.
"""
from __future__ import annotations

import logging
import subprocess
import uuid
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ...config import workspaces_dir
from ...core.jobqueue import check_control
from ..encode import encode_lossless
from ..ingest import decode_frames, popen_hidden
from ..upscale.engine_runner import (
    FRAME_TIMEOUT_S,
    _engine_env,
    _helper,
    engine_app_dir,
    engine_installed,
    engine_python,
)

log = logging.getLogger(__name__)

#: WanGP model type used for outpainting (LTX-2.5 22B distilled int8 — already installed by setup_engines.py ltx)
OUTPAINT_MODEL = "ltx2_25_22B_distilled"
#: generation canvas presets per aspect ratio (multiples of 64, about 0.9-1.0 MP)
RESOLUTIONS: dict[str, str] = {
    "16:9": "1280x704",
    "21:9": "1536x640",
    "4:3": "1280x960",
    "1:1": "1024x1024",
    "9:16": "704x1280",
}
DEFAULT_RESOLUTION = "1280x704"
#: frames per generation window (LTX frame counts are 8k+1; 49 = ~2 s at 24 fps)
WINDOW_FRAMES = 49
#: memory profile: 1 = keep the model in VRAM (~22.5 GiB), 4 = stream blocks from RAM
DEFAULT_PROFILE = 1
#: the In-Outpainting IC-LoRA (WanGP lora_dir "ltx2")
LORA_FILE = "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"


def outpaint_installed() -> bool:
    """True when the LTX engine (WanGP + LTX-2.5 weights) and the In-Outpainting IC-LoRA are installed."""
    return engine_installed("ltx25_x2") and (engine_app_dir("ltx") / "loras" / "ltx2" / LORA_FILE).is_file()


def outpaint_hint() -> str:
    return (
        "Widescreen generative outpainting needs the LTX engine (WanGP + LTX-2.5 22B) and the "
        f"In-Outpainting IC-LoRA ({LORA_FILE}). Run: python engines/setup_engines.py ltx"
    )


def default_resolution(aspect: float) -> str:
    """Generation canvas for an aspect ratio (about 1 MP, multiples of 64)."""
    if aspect >= 2.2:
        return RESOLUTIONS["21:9"]
    if aspect >= 1.55:
        return RESOLUTIONS["16:9"]
    if aspect >= 1.15:
        return RESOLUTIONS["4:3"]
    if aspect >= 0.85:
        return RESOLUTIONS["1:1"]
    return RESOLUTIONS["9:16"]


def ratio_string(aspect: float) -> str:
    """WanGP outpainting ratio string ("W:H", floats allowed) for a target aspect."""
    return f"{max(0.05, float(aspect)):.4f}:1"


class OutpaintRunner:
    """Runs engines/helpers/engine_outpaint.py (one WanGP process per clip)."""

    def __init__(
        self,
        ratio: str,
        resolution: str = "",
        prompt: str = "",
        profile: int = DEFAULT_PROFILE,
        seed: int = 42,
        window_frames: int = WINDOW_FRAMES,
    ):
        if not outpaint_installed():
            raise RuntimeError(outpaint_hint())
        self.ratio = ratio
        self.resolution = resolution or DEFAULT_RESOLUTION
        self.prompt = prompt or ""
        self.profile = int(profile or DEFAULT_PROFILE)
        self.seed = int(seed)
        self.window_frames = int(window_frames or WINDOW_FRAMES)

    def _build_command(self, src: Path, out: Path, work: Path) -> list[str]:
        return [
            str(engine_python("ltx")), "-u", str(_helper("engine_outpaint.py")),
            "--wangp", str(engine_app_dir("ltx")),
            "--in", str(src), "--out", str(out),
            "--ratio", self.ratio,
            "--resolution", self.resolution,
            "--prompt", self.prompt,
            "--profile", str(self.profile),
            "--attention", "sdpa",
            "--seed", str(self.seed),
            "--window-frames", str(self.window_frames),
        ]

    def run(
        self,
        frames: Iterator[np.ndarray],
        width: int,
        height: int,
        target_w: int,
        target_h: int,
        work_dir: str | Path,
        expected: int | None = None,
        ctl=None,
    ) -> list[np.ndarray]:
        """Outpaint the clip from (width, height) to (target_w, target_h); returns the frames."""
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        src = work / "input.mkv"
        out = work / "outpaint.mp4"
        out.unlink(missing_ok=True)
        # the clip is generated at 24 fps: write the source frames at that rate
        encode_lossless(frames, src, width, height, "24")
        cmd = self._build_command(src, out, work)
        log.info(
            "Widescreen outpainting %dx%d -> %dx%d (LTX-2.5 22B + In-Outpainting IC-LoRA, "
            "ratio %s, canvas %s, profile %d)",
            width, height, target_w, target_h, self.ratio, self.resolution, self.profile,
        )
        env = _engine_env("ltx")
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        proc = popen_hidden(
            cmd, cwd=str(engine_app_dir("ltx")), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        errors: list[str] = []
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                line = line.rstrip()
                if not line:
                    continue
                if line.startswith("PROGRESS ") or line.startswith("SAVED "):
                    log.info("[outpaint] %s", line)
                elif line.startswith("ERROR "):
                    errors.append(line[6:])
                    log.error("[outpaint] %s", line)
                else:
                    log.debug("[outpaint] %s", line)
            rc = proc.wait(timeout=FRAME_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("outpainting engine timed out") from None
        if rc != 0 or not out.exists():
            tail = " | ".join(errors) or "no output video"
            raise RuntimeError(f"outpainting engine failed (rc={rc}): {tail}")

        out_frames = list(decode_frames(out))
        if not out_frames:
            raise RuntimeError("outpainting engine produced an empty video")
        n = expected if expected is not None else len(out_frames)
        m = len(out_frames)
        if m != n:
            idx = [min(m - 1, round(i * (m - 1) / max(1, n - 1))) for i in range(n)]
            log.info("outpainting engine returned %d frames; resampled to %d", m, n)
            out_frames = [out_frames[i] for i in idx]
        res: list[np.ndarray] = []
        for f in out_frames:
            if f.shape[1] != target_w or f.shape[0] != target_h:
                f = cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_AREA)
            res.append(f)
        return res


def outpaint_frames(
    frames: Iterator[np.ndarray],
    width: int,
    height: int,
    target_w: int,
    target_h: int,
    aspect: float,
    resolution: str = "",
    prompt: str = "",
    seed: int = 42,
    window_frames: int = WINDOW_FRAMES,
    ctl=None,
) -> list[np.ndarray]:
    """Buffer the clip, outpaint it through WanGP and return the frames at (target_w, target_h)."""
    buf: list[np.ndarray] = []
    for f in frames:
        check_control(ctl)
        buf.append(f)
    if not buf:
        return []
    res = resolution if resolution and resolution != "auto" else default_resolution(aspect)
    runner = OutpaintRunner(
        ratio=ratio_string(aspect), resolution=res, prompt=prompt, seed=seed, window_frames=window_frames,
    )
    work = workspaces_dir() / "widescreen_outpaint" / uuid.uuid4().hex[:8]
    return runner.run(iter(buf), width, height, target_w, target_h, work, expected=len(buf), ctl=ctl)
