"""Ideogram 4.6 dev image-edit helper (runs in engines/venv_ideogram).

    python engine_ideogram.py --in in.png --out out.png --prompt "..."
                             --weights-dir DIR [--variant fp8|nf4|bf16]
                             [--steps 12] [--seed 0] [--no-snapback] [--device cuda]
                             [--magic-prompt]

Loads the weights from ``--weights-dir`` (a local diffusers-layout folder: transformer/,
vae/, text_encoder/, tokenizer/, scheduler/, model_index.json; the fp8/nf4 checkpoints are
detected by the loader).  Prints ``PROGRESS <0..1> <text>`` lines (the app logs them) and
``ERROR <text>`` on failure.  The output has the input image's size: the model works on a
32 px grid and the helper resizes back.  ``--snapback`` (default on) restores the pixels
the prompt did not change from the input.
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def progress(value: float, phase: str) -> None:
    print(f"PROGRESS {min(1.0, max(0.0, value)):.4f} {phase}", flush=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ideogram 4.6 dev image edit (reference-image editing)")
    ap.add_argument("--in", dest="inp", required=True, help="input image (PNG/JPEG/...)")
    ap.add_argument("--out", required=True, help="output PNG")
    ap.add_argument("--prompt", required=True, help="the edit instruction (plain text or a JSON caption)")
    ap.add_argument("--weights-dir", dest="weights_dir", required=True,
                    help="local diffusers-layout weights folder (transformer/, vae/, text_encoder/, ...)")
    ap.add_argument("--variant", default="fp8", help="label only (the loader detects quantization)")
    ap.add_argument("--steps", type=int, default=12, help="sampling steps (the model's preset is 12)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapback", action=argparse.BooleanOptionalAction, default=True,
                    help="restore the pixels the edit did not change from the input (default on)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--magic-prompt", action="store_true",
                    help="expand the prompt with the local Qwen3-VL magic-prompt LoRA (slow; bf16 weights only)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _parse_args(argv)
    try:
        import torch
        from PIL import Image
        from ideogram4 import PRESETS_4_6, Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
    except Exception as exc:  # pragma: no cover - broken venv
        print(f"ERROR ideogram4 import failed: {type(exc).__name__}: {exc}", flush=True)
        return 2

    if not os.path.isdir(a.weights_dir):
        print(f"ERROR weights folder not found: {a.weights_dir}", flush=True)
        return 2
    try:
        ref = Image.open(a.inp).convert("RGB")
    except Exception as exc:
        print(f"ERROR could not open input image: {exc}", flush=True)
        return 2
    print(
        f"[ideogram] input {ref.width}x{ref.height}, variant {a.variant}, steps {a.steps}, seed {a.seed}, "
        f"snapback {a.snapback}",
        flush=True,
    )

    progress(0.05, "loading Ideogram 4.6")
    t0 = time.time()
    config = Ideogram4_6PipelineConfig()
    config.weights_repo = a.weights_dir
    try:
        pipe = Ideogram4_6Pipeline.from_pretrained(config=config, device=a.device, dtype=torch.bfloat16)
    except Exception as exc:
        print(f"ERROR Ideogram 4.6 load failed: {type(exc).__name__}: {exc}", flush=True)
        return 3
    print(f"[ideogram] model ready in {time.time() - t0:.1f}s (device={a.device})", flush=True)

    preset = PRESETS_4_6["V4_6_TURBO_12"]
    steps = int(a.steps or preset.num_steps)
    prompt = a.prompt
    if a.magic_prompt:
        progress(0.25, "expanding prompt (magic-prompt LoRA)")
        try:
            from ideogram4 import Qwen3VlLoraMagicPrompt, resolve_lora_dir

            magic = Qwen3VlLoraMagicPrompt.from_pipeline(pipe, resolve_lora_dir(a.weights_dir), seed=a.seed)
            prompt = magic.expand(a.prompt, aspect_ratio="1:1", reference_images=[ref])
            print(f"[ideogram] expanded prompt:\n{prompt}", flush=True)
        except Exception as exc:
            print(f"ERROR magic prompt failed: {type(exc).__name__}: {exc}", flush=True)
            return 4

    progress(0.35, f"generating ({steps} steps)")
    t1 = time.time()
    try:
        with torch.no_grad():
            images = pipe(
                prompt,
                reference_images=[[ref]],
                num_steps=steps,
                mu=preset.mu,
                std=preset.std,
                alpha=preset.alpha,
                seed=a.seed,
                raise_on_caption_issues=False,
                snapback=bool(a.snapback),
            )
    except Exception as exc:
        print(f"ERROR Ideogram 4.6 generation failed: {type(exc).__name__}: {exc}", flush=True)
        return 5
    if not images:
        print("ERROR Ideogram 4.6 returned no image", flush=True)
        return 5
    img = images[0].convert("RGB")
    if img.size != ref.size:
        img = img.resize(ref.size, Image.LANCZOS)

    progress(0.95, "saving")
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    img.save(a.out, format="PNG")
    print(
        f"[ideogram] wrote {a.out} ({img.width}x{img.height}) in {time.time() - t1:.1f}s "
        f"(total {time.time() - t0:.1f}s)",
        flush=True,
    )
    progress(1.0, "done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
