#!/usr/bin/env python
"""LTX-2.5 upscale (x2) through WanGP's headless Python API — file based.

Runs inside ``engines/venv_ltx`` with the WanGP folder as working directory.
WanGP downloads the LTX-2.5 model files itself on the first run.

    python engine_ltx.py --wangp DIR --in SRC --out OUT
                         [--scale 2] [--method ltx25|ltx25_refine]
                         [--prompt ""] [--profile 4] [--attention sdpa] [--seed -1]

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


def main() -> int:
    ap = argparse.ArgumentParser(description="LTX-2.5 upscale through WanGP")
    ap.add_argument("--wangp", required=True, help="WanGP folder (contains wgp.py)")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="ltx25", choices=("ltx25", "ltx25_refine"))
    ap.add_argument("--scale", default="2")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--profile", default="4")
    ap.add_argument("--attention", default="sdpa")
    ap.add_argument("--seed", type=int, default=-1)
    a = ap.parse_args()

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
    params = {}
    if a.method == "ltx25_refine" and a.prompt.strip():
        params["refine_prompt"] = a.prompt.strip()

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
        t0 = time.time()
        job = session.submit_media_postprocessing(
            src,
            spatial_upsampling=spatial,
            spatial_postprocessing_parameters=params,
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
