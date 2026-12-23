#!/usr/bin/env python
"""LTX-2.5 upscale (x2) through WanGP's headless Python API — file based.

Runs inside ``engines/venv_ltx`` with the WanGP folder as working directory.
WanGP downloads the LTX-2.5 model files itself on the first run.

    python engine_ltx.py --wangp DIR --in SRC --out OUT
                         [--scale 2] [--method ltx25_refine|ltx25|ltx23]
                         [--prompt ""] [--gentle|--no-gentle]
                         [--refine-window 97] [--refine-tiles 0]
                         [--profile 4] [--attention sdpa] [--seed -1]

Methods (WanGP "LTX-2.5 upsampler"):
  * ``ltx25_refine`` (default) — the **Refine Details IC-LoRA**: the source is resized with
    Lanczos and refined in overlapping 1024x576 tiles fused at every denoise step, keeping
    framing / exposure / colour. ``--gentle`` (default) starts from the source latents
    (3 steps: closest to the source); ``--no-gentle`` rebuilds detail from noise (8 steps, the
    official ComfyUI Tiled Fusion graph). x1 (detail only), x1.5 and x2.
  * ``ltx25`` — the **Pixel Spatial Upscaler** IC-LoRA: a *creative* upscaler that re-renders the
    clip at 2x with generative detail (the source guide is downscaled by 2 and sampled from
    noise), so it invents content — not a restorer.
  * ``ltx23`` — the LTX-2.3 pixel spatial upscaler (same creative behaviour).

The prompt is the task-level ``prompt`` setting: the Detail Refiner's style prompt (describe look
only: sharpness, texture, grain, light — never name objects, every tile gets the whole prompt);
empty = WanGP's default style prompt. For the pixel upscalers empty = WanGP's default prompt.

Progress lines go to stdout as ``PROGRESS <0..1> <phase>``; failures print
``ERROR <message>`` and exit non-zero.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time


PIXEL_DEFAULT_PROMPT = "high quality, detailed, sharp, natural textures"


def style_prompt_for(method: str, prompt: str) -> str:
    """The task-level prompt WanGP receives.

    Detail Refiner: the style-only prompt (empty = WanGP's own default style prompt).
    Pixel upscalers: the prompt, or WanGP's generic default when empty.
    """
    prompt = (prompt or "").strip()
    if prompt:
        return prompt
    return "" if method == "ltx25_refine" else PIXEL_DEFAULT_PROMPT


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LTX-2.5 upscale through WanGP")
    ap.add_argument("--wangp", required=True, help="WanGP folder (contains wgp.py)")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="ltx25_refine", choices=("ltx25_refine", "ltx25", "ltx23"))
    ap.add_argument("--scale", default="2")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--gentle", dest="gentle", action="store_true", default=True,
                    help="Detail Refiner: start from the source latents, 3 steps (closest to the source)")
    ap.add_argument("--no-gentle", dest="gentle", action="store_false",
                    help="Detail Refiner: rebuild detail from noise, 8 steps (the ComfyUI graph)")
    ap.add_argument("--refine-window", type=int, default=97,
                    help="Detail Refiner temporal window in frames (49..121, step 8; 97 = training clips)")
    ap.add_argument("--refine-tiles", type=int, default=0,
                    help="Detail Refiner tiles per model call (0 = auto from free VRAM, max 16)")
    ap.add_argument("--profile", default="4")
    ap.add_argument("--attention", default="sdpa")
    ap.add_argument("--seed", type=int, default=-1)
    return ap


def main() -> int:
    a = build_parser().parse_args()

    root = os.path.abspath(a.wangp)
    src = os.path.abspath(a.src)
    out = os.path.abspath(a.out)
    if not os.path.isfile(os.path.join(root, "wgp.py")):
        print("ERROR WanGP not found in " + root, flush=True)
        return 2
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)

    scale = float(a.scale)
    spatial = f"{a.method}*{scale:g}"
    refine = a.method == "ltx25_refine"
    # The task-level ``prompt`` setting is what WanGP feeds to the upsampler (the Detail Refiner
    # copies it into refine_prompt; empty lets WanGP use its own style-only default prompt).
    style_prompt = style_prompt_for(a.method, a.prompt)
    print(f"PROGRESS 0 starting WanGP ({spatial}, profile {a.profile})", flush=True)
    from shared.api import init

    class Callbacks:
        last = -1.0

        def on_progress(self, p):
            try:
                v = float(p.progress or 0) / 100.0
                phase = (p.phase or p.status or "").strip()
                if getattr(p, "window_index", 0) and getattr(p, "window_count", 0):
                    phase += f" (window {p.window_index}/{p.window_count})"
                if abs(v - self.last) >= 0.005 or v >= 1.0:
                    self.last = v
                    print(f"PROGRESS {min(1.0, max(0.0, v)):.4f} {phase}", flush=True)
            except Exception:
                pass

        def on_stream(self, line):
            try:
                text = (line.text or "").rstrip()
                if text:
                    print(text, flush=True)
            except Exception:
                pass

        def on_error(self, error):
            print("ERROR " + str(getattr(error, "message", error)), flush=True)

    work = tempfile.mkdtemp(prefix="aive_ltx_")
    try:
        cli = ["--attention", a.attention, "--profile", str(a.profile)]
        session = init(root=root, output_dir=work, cli_args=cli, console_output=True, console_isatty=False)
        if refine:
            # The Detail Refiner knobs (gentle / temporal window / tiles per call) are WanGP
            # extension config, not API parameters: wgp.server_config["spatial_upsamplers"]["ltx2"].
            try:
                session.ensure_ready()
                import wgp as _wgp

                ext = _wgp.server_config.setdefault("spatial_upsamplers", {})
                cfg = dict(ext.get("ltx2") or {})
                cfg.update({
                    "refiner_gentle": bool(a.gentle),
                    "refiner_window_size": int(a.refine_window),
                    "refiner_tiles_per_call": int(a.refine_tiles),
                })
                ext["ltx2"] = cfg
                print(
                    "PROGRESS 0 Detail Refiner: gentle=%s window=%d tiles_per_call=%d prompt=%r"
                    % (bool(a.gentle), int(a.refine_window), int(a.refine_tiles), style_prompt[:70]),
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - keep WanGP defaults, never fail the job
                print("WARN could not set the Detail Refiner options: %s" % (exc,), flush=True)
        t0 = time.time()
        job = session.submit_media_postprocessing(
            src,
            spatial_upsampling=spatial,
            spatial_postprocessing_parameters={},
            prompt=style_prompt,
            seed=a.seed,
            callbacks=Callbacks(),
        )
        res = job.result()
        if not res.success:
            for err in res.errors or []:
                print("ERROR " + str(err), flush=True)
            return 4 if getattr(res, "cancelled", False) else 3
        files = [
            f for f in (res.generated_files or [])
            if os.path.splitext(f)[1].lower() in (".mp4", ".mkv", ".mov", ".webm")
        ]
        if not files:
            files = [
                os.path.join(work, f) for f in sorted(os.listdir(work))
                if f.lower().endswith((".mp4", ".mkv", ".mov", ".webm"))
            ]
        if not files:
            print("ERROR WanGP did not write a video (generated: %r)" % (res.generated_files,), flush=True)
            return 3
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(files[0], out)
        print("PROGRESS 1 done in %.0f s" % (time.time() - t0), flush=True)
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print("ERROR " + str(exc), flush=True)
        sys.exit(1)
