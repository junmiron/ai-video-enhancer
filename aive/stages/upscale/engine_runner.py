"""External-engine SR runners: RelayVSR, VOSR 2.0, Kandinsky-6-SR, LTX-2.5.

These engines are too heavy for the app venv — each pins its own torch and
diffusers generation and Python version — so they live in their own venvs under
``engines/`` (created by ``engines/setup_engines.py``) and run as child
processes:

* streaming engines (RelayVSR, VOSR 2.0, Kandinsky-6-SR): one long-lived process
  per pass speaks the framed RGB24 protocol of ``engines/helpers/engine_stream.py``;
  the process stays alive across scene segments, so the model loads once per job.
* file-based engine (LTX-2.5 through WanGP): a segment is written to a temporary
  video, upscaled by ``engines/helpers/engine_ltx.py`` and decoded back.
"""
from __future__ import annotations

import collections
import logging
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..encode import encode_lossless
from ..ingest import decode_frames, popen_hidden

log = logging.getLogger(__name__)

END = 0
QUIT = 0xFFFFFFFF

#: default seconds to wait for one engine frame before giving up (env override)
FRAME_TIMEOUT_S = float(os.environ.get("AIVE_ENGINE_TIMEOUT", "3600"))


@dataclass(frozen=True)
class EngineSpec:
    """Static description of an engine-backed SR model."""

    name: str  # manifest model name
    engine: str  # helper engine id: relayvsr | vosr | kandinsky | ltx
    scale: int  # native output scale factor
    kind: str  # "stream" (framed pipe) | "file" (whole-segment video)


ENGINE_SPECS: dict[str, EngineSpec] = {
    "relayvsr_x4": EngineSpec("relayvsr_x4", "relayvsr", 4, "stream"),
    "vosr_x2": EngineSpec("vosr_x2", "vosr", 2, "stream"),
    "kandinsky_x2": EngineSpec("kandinsky_x2", "kandinsky", 2, "stream"),
    "kandinsky_x4": EngineSpec("kandinsky_x4", "kandinsky", 4, "stream"),
    "kandinsky_imagesr_x2": EngineSpec("kandinsky_imagesr_x2", "kandinsky_imagesr", 2, "stream"),
    "kandinsky_imagesr_x4": EngineSpec("kandinsky_imagesr_x4", "kandinsky_imagesr", 4, "stream"),
    "ltx25_x2": EngineSpec("ltx25_x2", "ltx", 2, "file"),
    "taomate_x2": EngineSpec("taomate_x2", "taomate", 2, "file"),
    "taomate_x3": EngineSpec("taomate_x3", "taomate", 3, "file"),
    "taomate_x4": EngineSpec("taomate_x4", "taomate", 4, "file"),
}

ENGINE_NAMES = tuple(ENGINE_SPECS)

#: engine id -> venv / installer name (Kandinsky ImageSR shares the Kandinsky venv)
ENGINE_VENV: dict[str, str] = {
    "relayvsr": "relayvsr",
    "vosr": "vosr",
    "kandinsky": "kandinsky",
    "kandinsky_imagesr": "kandinsky",
    "ltx": "ltx",
    "audio": "audio",
    "taomate": "taomate",
}


def engine_spec(name: str) -> EngineSpec:
    if name not in ENGINE_SPECS:
        raise ValueError(f"Unknown engine SR model '{name}'. Known: {list(ENGINE_SPECS)}")
    return ENGINE_SPECS[name]


def engines_dir() -> Path:
    """Folder holding the engine venvs / code / weights.

    ``AIVE_ENGINES_DIR`` overrides; in a repo checkout (``.git`` present) it is
    ``<repo>/engines``; in the packaged launcher it is
    ``%LOCALAPPDATA%/ai-video-enhancer/engines`` (independent of launcher updates).
    """
    env = os.environ.get("AIVE_ENGINES_DIR")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[3]
    if (repo / ".git").exists():
        return repo / "engines"
    from ...config import model_cache_dir

    # packaged launcher: beside the model cache, under %LOCALAPPDATA% (not roaming)
    return model_cache_dir().parent / "engines"


def engine_venv(engine: str) -> str:
    """Venv / installer name for an engine id (``ENGINE_VENV``)."""
    return ENGINE_VENV.get(engine, engine)


def engine_python(engine: str) -> Path:
    base = engines_dir() / f"venv_{engine_venv(engine)}"
    return base / "Scripts" / "python.exe" if sys.platform == "win32" else base / "bin" / "python"


def engine_app_dir(engine: str) -> Path:
    apps = engines_dir() / "apps"
    return {
        "relayvsr": apps / "relayvsr",
        "vosr": apps / "vosr",
        "kandinsky": apps / "kandinsky",
        "kandinsky_imagesr": apps / "kandinsky",
        "ltx": apps / "wangp",
        "audio": apps / "audio",
        "taomate": apps / "taomate",
    }[engine]


def engine_installed(name: str) -> bool:
    """True when the engine venv, code and weights are in place."""
    spec = engine_spec(name)
    eng = spec.engine
    if not engine_python(eng).exists():
        return False
    app = engine_app_dir(eng)
    if eng == "relayvsr":
        return (
            (app / "refvsr_inference").exists()
            and (app / "weights" / "wan.safetensors").exists()
            and (app / "weights" / "flash.safetensors").exists()
        )
    if eng == "vosr":
        return (
            (app / "inference_vosr_onestep.py").exists()
            and (app / "preset" / "ckpts" / "VOSR2" / "checkpoints" / "ema_model.safetensors").exists()
        )
    if eng == "kandinsky":
        hf = app / "hf" / "hub"
        return hf.exists() and any(p.name.startswith("models--kandinskylab--Kandinsky-6.0") for p in hf.iterdir())
    if eng == "kandinsky_imagesr":
        hf = app / "hf" / "hub"
        sp = engine_python(eng).parent.parent / "Lib" / "site-packages"
        return (
            (sp / "kandinsky_image_sr").exists()
            and hf.exists()
            and any(p.name.startswith("models--kandinskylab--Kandinsky-ImageSR") for p in hf.iterdir())
        )
    if eng == "ltx":
        return (app / "wgp.py").exists()
    if eng == "taomate":
        w = app / "weights"
        sp = engine_python(eng).parent.parent / "Lib" / "site-packages"
        return (
            (sp / "h3vsr").exists()
            and (w / "MiniMax-H3" / "Ref2VA" / "transformer" / "config.json").exists()
            and (w / "MiniMax-H3" / "Ref2VA" / "text_encoder" / "config.json").exists()
            and (w / "MiniMax-H3" / "Ref2VA" / "video_vae" / "config.json").exists()
            and (w / "TaoMate-RefVSR" / "adapter.safetensors").exists()
            and (w / "TaoMate-RefVSR" / "upsampler.safetensors").exists()
            and (w / "TaoMate-RefVSR" / "config.json").exists()
        )
    return False


def engine_hint(name: str) -> str:
    spec = engine_spec(name)
    venv = engine_venv(spec.engine)
    return (
        f"Engine '{venv}' is not installed. Run: "
        f"python engines/setup_engines.py {venv}"
    )


def _engine_env(engine: str) -> dict:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if engine in ("kandinsky", "kandinsky_imagesr"):
        env["HF_HOME"] = str(engine_app_dir("kandinsky") / "hf")
    return env


def _helper(name: str) -> Path:
    """Adapter script: shipped with the app (checkout and launcher both carry engines/helpers)."""
    shipped = Path(__file__).resolve().parents[3] / "engines" / "helpers" / name
    return shipped if shipped.exists() else engines_dir() / "helpers" / name


class _End:
    """Sentinel: the engine finished the current stream."""


class _Closed:
    """Sentinel: the engine process closed stdout."""


_END = _End()
_CLOSED = _Closed()


class EngineStreamRunner:
    """One long-lived streaming-engine process (RelayVSR / VOSR / Kandinsky).

    ``stream(frames)`` feeds frames and yields upscaled frames in order; the
    process stays alive afterwards for the next segment.
    """

    def __init__(self, model_name: str, width: int, height: int, scale: int | None = None):
        spec = engine_spec(model_name)
        if spec.kind != "stream":
            raise ValueError(f"{model_name} is not a streaming engine")
        if not engine_installed(model_name):
            raise RuntimeError(engine_hint(model_name))
        self.model_name = model_name
        self.engine = spec.engine
        self.width, self.height = width, height
        self.scale = int(scale or spec.scale)
        self.out_w, self.out_h = width * self.scale, height * self.scale
        self.frame_bytes = width * height * 3
        self.out_bytes = self.out_w * self.out_h * 3
        self._q: queue.Queue = queue.Queue()
        self._stderr: collections.deque[str] = collections.deque(maxlen=60)
        self._stream_open = False

        python = engine_python(spec.engine)
        helper = _helper("engine_stream.py")
        app_dir = engine_app_dir(spec.engine)
        cmd = [str(python), "-u", str(helper), "--engine", spec.engine,
               "--w", str(width), "--h", str(height), "--u", str(self.scale)]
        # optional tuning flags, e.g. AIVE_ENGINE_EXTRA_ARGS="--vae-backend torch --eager"
        cmd += os.environ.get("AIVE_ENGINE_EXTRA_ARGS", "").split()
        log.info("Starting %s engine: %dx%d -> %dx%d (%s)", model_name, width, height,
                 self.out_w, self.out_h, python)
        self.proc = popen_hidden(
            cmd,
            cwd=str(app_dir),
            env=_engine_env(spec.engine),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._t_out = threading.Thread(target=self._read_stdout, daemon=True)
        self._t_err = threading.Thread(target=self._read_stderr, daemon=True)
        self._t_out.start()
        self._t_err.start()

    # -- pipe threads ---------------------------------------------------------

    def _read_stdout(self) -> None:
        stream = self.proc.stdout
        try:
            while True:
                hdr = stream.read(4)
                if not hdr or len(hdr) < 4:
                    break
                (n,) = struct.unpack("<I", hdr)
                if n == END:
                    self._q.put(_END)
                    continue
                if n == QUIT:
                    break
                payload = stream.read(n)
                if payload is None or len(payload) < n:
                    break
                if n != self.out_bytes:
                    self._q.put(RuntimeError(f"engine frame size {n} != expected {self.out_bytes}"))
                    break
                self._q.put(np.frombuffer(payload, dtype=np.uint8).reshape(self.out_h, self.out_w, 3).copy())
        finally:
            self._q.put(_CLOSED)

    def _read_stderr(self) -> None:
        stream = self.proc.stderr
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                self._stderr.append(line)
                log.info("[%s] %s", self.engine, line)
        except Exception:  # pragma: no cover - pipe closed during shutdown
            pass

    def _tail(self) -> str:
        return " | ".join(list(self._stderr)[-8:])

    # -- frame exchange ---------------------------------------------------------

    def push(self, frame: np.ndarray) -> None:
        if frame.shape[0] != self.height or frame.shape[1] != self.width or frame.shape[2] != 3:
            raise ValueError(f"frame shape {frame.shape} does not match engine input {self.height}x{self.width}x3")
        data = np.ascontiguousarray(frame).tobytes()
        try:
            self.proc.stdin.write(struct.pack("<I", len(data)))
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
            self._stream_open = True
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"{self.engine} engine pipe closed ({exc}): {self._tail()}") from None

    def push_end(self) -> None:
        try:
            self.proc.stdin.write(struct.pack("<I", END))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def _next(self, timeout: float | None) -> np.ndarray | _End:
        try:
            item = self._q.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f"{self.engine} engine timed out after {timeout:.0f}s: {self._tail()}") from None
        if item is _CLOSED:
            raise RuntimeError(
                f"{self.engine} engine exited unexpectedly (rc={self.proc.poll()}): {self._tail()}"
            )
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, frames: Iterator[np.ndarray], ctl=None) -> Iterator[np.ndarray]:
        """Feed ``frames`` to the engine and yield the upscaled frames in order."""
        self._stream_open = True
        for frame in frames:
            if ctl is not None and getattr(ctl, "cancelled", False):
                break
            self.push(frame)
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if item is _END:
                    raise RuntimeError(f"{self.engine} engine ended the stream early: {self._tail()}")
                if item is _CLOSED:
                    raise RuntimeError(
                        f"{self.engine} engine exited unexpectedly (rc={self.proc.poll()}): {self._tail()}"
                    )
                if isinstance(item, Exception):
                    raise item
                yield item
        self.push_end()
        self._stream_open = False
        while True:
            item = self._next(timeout=FRAME_TIMEOUT_S)
            if item is _END:
                return
            yield item

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                if self._stream_open:
                    self.push_end()
                try:
                    self.proc.stdin.write(struct.pack("<I", QUIT))
                    self.proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001 - cleanup must never fail a job
            pass
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except Exception:
                pass


class EngineFileRunner:
    """Whole-segment, file-based engines: LTX-2.5 (WanGP) and TaoMate-RefVSR (H3 Ref2VA).

    The segment is written to a temporary lossless video, the engine restores the
    clip and the frames are decoded back (resampled to the expected frame count when
    the engine's own frame rate differs, e.g. LTX and TaoMate generate at 24/25 fps).
    """

    def __init__(
        self,
        model_name: str,
        scale: int | None = None,
        prompt: str = "",
        refs: tuple[str, ...] = (),
        hd_ref: str | None = None,
        steps: int = 2,
        sigma: float = 0.5,
        seed: int = 42,
    ):
        spec = engine_spec(model_name)
        if spec.kind != "file":
            raise ValueError(f"{model_name} is not a file-based engine")
        if not engine_installed(model_name):
            raise RuntimeError(engine_hint(model_name))
        self.model_name = model_name
        self.engine = spec.engine
        self.scale = int(scale or spec.scale)
        self.prompt = prompt or ""
        self.refs = tuple(str(r) for r in (refs or ()) if str(r).strip())
        self.hd_ref = str(hd_ref) if hd_ref else None
        self.steps = int(steps or 2)
        self.sigma = float(sigma) if sigma else 0.5
        self.seed = int(seed)

    def _build_command(self, src: Path, out: Path, work: Path) -> list[str]:
        python = str(engine_python(self.engine))
        if self.engine == "taomate":
            if not self.prompt.strip():
                raise RuntimeError(
                    "TaoMate-RefVSR needs a restoration prompt: describe the subject, materials and what "
                    "each <Picture N> reference should guide (Settings -> TaoMate-RefVSR)."
                )
            for ref in (*self.refs, *([self.hd_ref] if self.hd_ref else [])):
                if not Path(ref).is_file():
                    raise RuntimeError(f"TaoMate-RefVSR reference image not found: {ref}")
            prompt_file = work / "prompt.txt"
            prompt_file.write_text(self.prompt.strip(), encoding="utf-8")
            weights = engine_app_dir("taomate") / "weights"
            cmd = [
                python, "-u", "-m", "h3vsr.cli",
                "--input", str(src), "--output", str(out),
                "--model-root", str(weights / "MiniMax-H3"),
                "--weights", str(weights / "TaoMate-RefVSR"),
                "--prompt-file", str(prompt_file),
                "--scale", str(self.scale),
                "--steps", str(self.steps), "--sigma", str(self.sigma), "--seed", str(self.seed),
                # single 32 GB GPU: stream the Qwen text encoder and H3 blocks from CPU
                "--low-vram", "--tp", "1", "--ulysses", "1",
                "--work-dir", str(work),
            ]
            for ref in self.refs:
                cmd += ["--ref", ref]
            if self.hd_ref:
                cmd += ["--hd-reference", self.hd_ref]
            return cmd
        cmd = [
            python, "-u", str(_helper("engine_ltx.py")),
            "--wangp", str(engine_app_dir(self.engine)),
            "--in", str(src), "--out", str(out),
            "--method", "ltx25", "--scale", str(self.scale),
            "--profile", "4", "--attention", "sdpa", "--seed", "-1",
        ]
        if self.prompt:
            cmd += ["--prompt", self.prompt]
        return cmd

    def run(
        self,
        frames: Iterator[np.ndarray],
        width: int,
        height: int,
        work_dir: str | Path,
        expected: int | None = None,
        ctl=None,
    ) -> list[np.ndarray]:
        """Write the segment to a temp video, restore it with the engine, return the frames."""
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        src = work / "input.mkv"
        out = work / "output.mp4"
        out.unlink(missing_ok=True)
        # temp input video at 25 fps: the engine works on a video file, not a pipe
        encode_lossless(frames, src, width, height, "25")
        cmd = self._build_command(src, out, work)
        label = "TaoMate-RefVSR" if self.engine == "taomate" else "WanGP LTX-2.5"
        log.info("Starting %s engine (%s x%d) on %dx%d", self.model_name, label, self.scale, width, height)
        env = _engine_env(self.engine)
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        proc = popen_hidden(cmd, cwd=str(engine_app_dir(self.engine)), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
        errors: list[str] = []
        stages = ("Full clip:", "Preparing", "Encoding", "Upscaling", "Loading", "Decoding", "Saved")
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                line = line.rstrip()
                if not line:
                    continue
                if line.startswith("PROGRESS "):
                    log.info("[%s] %s", self.engine, line)
                elif line.startswith("ERROR "):
                    errors.append(line[6:])
                    log.error("[%s] %s", self.engine, line)
                elif self.engine == "taomate" and line.startswith(stages):
                    log.info("[%s] %s", self.engine, line)
                else:
                    log.debug("[%s] %s", self.engine, line)
            rc = proc.wait(timeout=FRAME_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError(f"{self.engine} engine timed out") from None
        if rc != 0 or not out.exists():
            tail = " | ".join(errors) or "no output video"
            raise RuntimeError(f"{self.engine} engine failed (rc={rc}): {tail}")

        frames_out = list(decode_frames(out))
        if not frames_out:
            raise RuntimeError(f"{self.engine} engine produced an empty video")
        out_h, out_w = frames_out[0].shape[:2]
        want_w, want_h = width * self.scale, height * self.scale
        if (out_w, out_h) != (want_w, want_h):
            import cv2

            frames_out = [cv2.resize(f, (want_w, want_h), interpolation=cv2.INTER_LANCZOS4) for f in frames_out]
        n = expected if expected is not None else len(frames_out)
        m = len(frames_out)
        if m == n:
            return frames_out
        # the engines generate at their own frame rate: resample to the expected count
        idx = [min(m - 1, round(i * (m - 1) / max(1, n - 1))) for i in range(n)]
        log.info("%s engine returned %d frames; resampled to %d", self.engine, m, n)
        return [frames_out[i] for i in idx]

    def close(self) -> None:
        """Nothing persistent to release (one process per segment)."""
