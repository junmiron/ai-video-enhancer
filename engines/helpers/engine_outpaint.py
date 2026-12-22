#!/usr/bin/env python
"""Generative widescreen outpainting through WanGP (LTX-2.5 22B + In-Outpainting IC-LoRA).

Runs inside ``engines/venv_ltx`` with the WanGP folder as working directory.

The input clip (any aspect) is expanded to the target aspect ratio: the source
frames are the control video (``video_prompt_type="V"``) and WanGP's spatial
outpainting (``video_guide_outpainting_ratio``) fills the new canvas with the
LTX-2.3/2.5 In-Outpainting IC-LoRA (``LTX2_OUTPAINTING_METHOD = 2``, the
"new outpainting" path: mask built from the expansion dims).

Long clips are processed in windows of ``--window-frames`` frames (default 49 =
~2 s at 24 fps; LTX frame counts are 8k+1, minimum 17) in one WanGP process, so
the 22B model is loaded once. The windows are trimmed back to their source
length and concatenated into ``--out``.

    python engine_outpaint.py --wangp DIR --in SRC --out OUT --ratio 16:9
                              [--resolution 1280x704] [--prompt ""]
                              [--profile 1] [--attention sdpa] [--seed 42]
                              [--steps 8] [--window-frames 49] [--fps 24]

Progress lines go to stdout as ``PROGRESS <0..1> <phase>``; the last line is
``SAVED <path>``; failures print ``ERROR <message>`` and exit non-zero.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

#: neutral prompt used when the user leaves the prompt empty (WanGP wants a non-empty prompt)
DEFAULT_PROMPT = "A natural, seamless continuation of the scene."
MODEL_TYPE = "ltx2_25_22B_distilled"


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe_video(path: Path) -> dict:
    """Width, height, frame count and fps of a video (ffprobe, exact frame count)."""
    r = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate", "-of", "json", str(path),
    ])
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()[:300]}")
    st = json.loads(r.stdout)["streams"][0]
    num, den = (st.get("r_frame_rate") or "24/1").split("/")
    return {
        "width": int(st["width"]), "height": int(st["height"]),
        "frames": int(st.get("nb_read_frames") or 0),
        "fps": float(num) / max(1.0, float(den)),
    }


def valid_frames(n: int) -> int:
    """Smallest LTX-valid frame count >= n (8k+1, at least 17)."""
    n = max(17, int(n))
    rem = (n - 1) % 8
    return n if rem == 0 else n + (8 - rem)


def cut_window(src: Path, dst: Path, start: int, count: int, padded: int, fps: float) -> None:
    """Write frames [start, start+count) of src to dst, cloning the last frame up to ``padded``."""
    vf = f"trim=start_frame={start}:end_frame={start + count},setpts=PTS-STARTPTS"
    if padded > count:
        vf += f",tpad=stop_mode=clone:stop={padded - count}"
    r = _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
        "-vf", vf, "-frames:v", str(padded), "-r", f"{fps:g}",
        "-c:v", "libx264", "-crf", "8", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst),
    ])
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg cut failed: {r.stderr.strip()[:300]}")


def concat_outputs(parts: list[tuple[Path, int]], out: Path, fps: float) -> None:
    """Concatenate engine outputs, keeping the first ``keep`` frames of each part."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for p, _ in parts:
        cmd += ["-i", str(p)]
    chains = []
    labels = []
    for i, (_, keep) in enumerate(parts):
        chains.append(f"[{i}:v]trim=end_frame={keep},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    fc = ";".join(chains) + ";" + "".join(labels) + f"concat=n={len(parts)}:v=1:a=0[out]"
    cmd += [
        "-filter_complex", fc, "-map", "[out]", "-r", f"{fps:g}",
        "-c:v", "libx264", "-crf", "8", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", str(out),
    ]
    r = _run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed: {r.stderr.strip()[:300]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="LTX-2.5 spatial outpainting through WanGP")
    ap.add_argument("--wangp", required=True, help="WanGP folder (contains wgp.py)")
    ap.add_argument("--in", dest="src", required=True, help="Source clip")
    ap.add_argument("--out", required=True, help="Outpainted clip (mp4)")
    ap.add_argument("--ratio", required=True, help="Target aspect ratio, e.g. 16:9 or 21:9")
    ap.add_argument("--resolution", default="1280x704", help="Generation canvas WxH (multiple of 64)")
    ap.add_argument("--prompt", default="", help="Optional prompt describing the new regions")
    ap.add_argument("--profile", default="1", help="WanGP memory profile (1 = resident, 4 = streamed)")
    ap.add_argument("--attention", default="sdpa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--window-frames", type=int, default=49, help="Frames per generation window (0 = one clip)")
    ap.add_argument("--fps", type=float, default=24.0)
    a = ap.parse_args()

    root = os.path.abspath(a.wangp)
    src = Path(a.src).resolve()
    out = Path(a.out).resolve()
    if not (Path(root) / "wgp.py").is_file():
        print("ERROR WanGP not found in " + root, flush=True)
        return 2
    if not src.is_file():
        print("ERROR source clip not found: " + str(src), flush=True)
        return 2

    try:
        info = probe_video(src)
        total = info["frames"]
        if total <= 0:
            raise RuntimeError("source clip has no video frames")
        window = int(a.window_frames) or total
        # window size must itself be a valid LTX frame count (8k+1, >= 17)
        window = min(total, valid_frames(window)) if window < total else total
        starts = list(range(0, total, window))
        n_win = len(starts)
        print(f"PROGRESS 0 preparing {total} frames in {n_win} window(s) of <= {window}", flush=True)

        os.chdir(root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from shared.api import init

        session = init(root=Path(root), cli_args=["--attention", a.attention, "--profile", str(a.profile)])
        # The In-Outpainting IC-LoRA is WanGP's "new outpainting" path (method 2);
        # the default (1) would use the older ic-lora-outpaint.
        import models.ltx2.ltx2 as ltx2_mod
        import models.ltx2.ltx2_handler as ltx2_handler

        ltx2_handler.LTX2_OUTPAINTING_METHOD = 2
        ltx2_mod.LTX2_OUTPAINTING_METHOD = 2

        work = Path(tempfile.mkdtemp(prefix="aive_outpaint_"))
        parts: list[tuple[Path, int]] = []
        prompt = a.prompt.strip() or DEFAULT_PROMPT
        try:
            for wi, start in enumerate(starts):
                count = min(window, total - start)
                padded = valid_frames(count)
                chunk_in = work / f"in_{wi:03d}.mp4"
                cut_window(src, chunk_in, start, count, padded, a.fps)
                settings = {
                    "model_type": MODEL_TYPE,
                    "prompt": prompt,
                    "negative_prompt": "",
                    "resolution": a.resolution,
                    "video_length": padded,
                    "duration_seconds": 0,
                    "force_fps": a.fps,
                    "num_inference_steps": int(a.steps),
                    "seed": int(a.seed) + wi,
                    "video_guide": str(chunk_in),
                    "video_prompt_type": "V",
                    "video_guide_outpainting": "0 0 0 0",
                    "video_guide_outpainting_ratio": a.ratio,
                }
                print(f"PROGRESS {wi / n_win:.2f} window {wi + 1}/{n_win} ({count} frames, canvas {a.resolution})", flush=True)
                job = session.submit_task(settings)
                last = -1.0
                win_prog = 0.0
                for ev in job.events.iter(timeout=0.5):
                    if ev.kind == "progress":
                        p = ev.data
                        frac = float(getattr(p, "progress", 0.0) or 0.0)
                        phase = str(getattr(p, "phase", "") or "")
                        # phase-local progress values: keep the window progress monotonic
                        win_prog = max(win_prog, min(1.0, max(0.0, frac / 100.0 if frac > 1.0 else frac)))
                        overall = (wi + win_prog) / n_win
                        if abs(overall - last) >= 0.01:
                            last = overall
                            step = getattr(p, "current_step", None)
                            total_steps = getattr(p, "total_steps", None)
                            extra = f" step {step}/{total_steps}" if step is not None and total_steps else ""
                            print(f"PROGRESS {overall:.2f} window {wi + 1}/{n_win} {phase}{extra}", flush=True)
                res = job.result()
                if not res.success:
                    msgs = " | ".join(str(getattr(e, "message", e)) for e in (getattr(res, "errors", None) or []))
                    raise RuntimeError(f"WanGP failed on window {wi + 1}: {msgs or 'unknown error'}")
                files = list(getattr(res, "generated_files", None) or [])
                if not files:
                    raise RuntimeError(f"WanGP produced no file for window {wi + 1}")
                part = work / f"out_{wi:03d}.mp4"
                shutil.copyfile(files[0], part)
                parts.append((part, count))
                print(f"PROGRESS {(wi + 1) / n_win:.2f} window {wi + 1}/{n_win} done ({count} frames kept)", flush=True)
            # trim every part back to its source frame count (padded windows) and join them
            concat_outputs(parts, out, a.fps)
            print(f"SAVED {out}", flush=True)
            return 0
        finally:
            shutil.rmtree(work, ignore_errors=True)
    except Exception as ex:  # noqa: BLE001 - report to the parent process
        print("ERROR " + str(ex).replace("\n", " ")[:800], flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
