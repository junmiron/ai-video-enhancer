"""Ideogram 4.6 dev image-edit helper (runs in engines/venv_ideogram).

    python engine_ideogram.py --in in.png --out out.png --prompt "..."
                             --weights-dir DIR [--variant fp8|nf4|bf16]
                             [--steps 12] [--seed 0] [--no-snapback] [--device cuda]
                             [--magic-prompt]
                             [--lora PATH ...] [--lora-strength 0.5]
                             [--outpaint-mask MASK.png]

LoRA: ``--lora`` wraps the diffusion transformer's Linear layers (attention qkv/o, feed_forward
w1/w2/w3, adaln_modulation) of the ai-toolkit diffusers-style safetensors with
``base(x) + strength * (alpha/rank) * (x A^T) B^T`` — the Outpaint LoRA
(ausboss/Ideogram-4.6-Dev-Outpaint-LoRA, rank 32 / alpha 32) runs at strength 0.5.
``--outpaint-mask`` (white = the gray area to paint) runs Ideogram 4.6 Snapback with the
workflow's settings (change threshold 255, blur 0, feather 24 px, shade match): the original
pixels outside the mask are put back over the generated canvas.  Combined with a canvas padded
with flat gray #808080 (the reference image), that is the outpainting recipe of the LoRA card.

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
import re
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
    ap.add_argument("--lora", action="append", default=[], metavar="PATH",
                    help="safetensors LoRA for the diffusion transformer (ai-toolkit format); repeatable")
    ap.add_argument("--lora-strength", dest="lora_strength", type=float, default=0.5,
                    help="LoRA strength (default 0.5 = the Outpaint LoRA's recommended setting)")
    ap.add_argument("--outpaint-mask", dest="outpaint_mask", default="",
                    help="PNG mask (white = the area to paint): run Snapback with this mask after sampling")
    return ap.parse_args(argv)


_LORA_KEY = re.compile(r"^(?:diffusion_model\.)?(.+)\.lora_(A|B)\.weight$")


def lora_module_paths(keys) -> list[str]:
    """Module paths targeted by a LoRA state dict (pure; ``diffusion_model.`` prefix stripped)."""
    mods: dict[str, set] = {}
    for k in keys:
        m = _LORA_KEY.match(str(k))
        if m:
            mods.setdefault(m.group(1), set()).add(m.group(2))
    return sorted(p for p, kinds in mods.items() if kinds == {"A", "B"})


def _resolve_parent(root, path: str):
    """Walk ``layers.0.attention.qkv`` from the transformer root -> (parent, attr name)."""
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur, parts[-1]


def apply_lora_weights(transformer, state: dict, strength: float = 0.5, alpha: float | None = None) -> int:
    """Wrap every Linear targeted by ``state`` with ``base(x) + scale * (x A^T) B^T``.

    ``state`` maps safetensors keys (``diffusion_model.layers.N...lora_A/B.weight``) to tensors.
    Returns the number of wrapped layers.  ``alpha`` defaults to the rank (ai-toolkit LoRAs are
    saved with alpha == rank, so scale == strength).
    """
    import torch

    class _LoraLinear(torch.nn.Module):
        def __init__(self, base, a, b, scale: float):
            super().__init__()
            self.base = base
            self.register_buffer("lora_a", a.contiguous())
            self.register_buffer("lora_b", b.contiguous())
            self.scale = float(scale)
            self.in_features = int(a.shape[1])
            self.out_features = int(b.shape[0])

        def forward(self, x):
            out = self.base(x)
            a = self.lora_a.to(device=x.device, dtype=x.dtype)
            b = self.lora_b.to(device=x.device, dtype=x.dtype)
            delta = torch.nn.functional.linear(torch.nn.functional.linear(x, a), b)
            return out + delta * self.scale

    groups: dict[str, dict] = {}
    for k, v in state.items():
        m = _LORA_KEY.match(str(k))
        if m:
            groups.setdefault(m.group(1), {})[m.group(2)] = v
    applied = 0
    for path in sorted(groups):
        ab = groups[path]
        if "A" not in ab or "B" not in ab:
            continue
        a, b = ab["A"].detach().float(), ab["B"].detach().float()
        try:
            parent, name = _resolve_parent(transformer, path)
            target = parent[int(name)] if name.isdigit() else getattr(parent, name)
        except (AttributeError, IndexError, KeyError, TypeError):
            print(f"[ideogram] WARN LoRA target not found: {path}", flush=True)
            continue
        in_f = int(getattr(target, "in_features", -1) or -1)
        out_f = int(getattr(target, "out_features", -1) or -1)
        if a.shape[1] != in_f or b.shape[0] != out_f:
            print(f"[ideogram] WARN LoRA shape mismatch at {path}: A {tuple(a.shape)} B {tuple(b.shape)} "
                  f"vs layer in={in_f} out={out_f}", flush=True)
            continue
        rank = int(a.shape[0])
        scale = float(strength) * (float(alpha) if alpha is not None else float(rank)) / max(1, rank)
        # the wrapper holds A/B as buffers: put them on the layer's device (the base layer lives on
        # the GPU), float32; forward casts to the input dtype (a CPU resident LoRA broke the run
        # with "mat2 is on cpu, different from cuda:0")
        ref = next(iter(list(target.parameters()) + list(target.buffers())), None)
        if ref is not None:
            a, b = a.to(ref.device), b.to(ref.device)
        wrapper = _LoraLinear(target, a.contiguous(), b.contiguous(), scale)
        if name.isdigit():
            parent[int(name)] = wrapper
        else:
            setattr(parent, name, wrapper)
        applied += 1
    return applied


def apply_lora(transformer, lora_path: str, strength: float = 0.5, alpha: float | None = None) -> int:
    """Load a safetensors LoRA file and wrap the transformer's layers with it."""
    from safetensors.torch import load_file

    return apply_lora_weights(transformer, load_file(lora_path), strength=strength, alpha=alpha)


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
        f"snapback {a.snapback}, lora {[os.path.basename(x) for x in a.lora] or 'none'} "
        f"@{a.lora_strength:g}, outpaint mask {a.outpaint_mask or 'none'}",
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

    for lora_path in a.lora:
        if not os.path.isfile(lora_path):
            print(f"ERROR LoRA file not found: {lora_path}", flush=True)
            return 3
        try:
            n = apply_lora(pipe.conditional_transformer, lora_path, strength=a.lora_strength)
        except Exception as exc:
            print(f"ERROR LoRA load failed ({os.path.basename(lora_path)}): {type(exc).__name__}: {exc}", flush=True)
            return 3
        print(f"[ideogram] LoRA {os.path.basename(lora_path)} applied to {n} layers "
              f"(strength {a.lora_strength:g})", flush=True)
        if n == 0:
            print("ERROR the LoRA matched no transformer layer", flush=True)
            return 3

    outpaint_mask = None
    if a.outpaint_mask:
        try:
            outpaint_mask = Image.open(a.outpaint_mask).convert("L")
        except Exception as exc:
            print(f"ERROR could not open outpaint mask: {exc}", flush=True)
            return 2
        if outpaint_mask.size != ref.size:
            outpaint_mask = outpaint_mask.resize(ref.size, Image.NEAREST)
        print(f"[ideogram] outpaint snapback with mask {outpaint_mask.size[0]}x{outpaint_mask.size[1]} "
              "(change threshold 255, blur 0, feather 24 px, shade match)", flush=True)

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
                snapback=bool(a.snapback and outpaint_mask is None),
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
    if outpaint_mask is not None:
        # Ideogram 4.6 Snapback (the ComfyUI node's settings): put the original pixels outside the
        # painted area back, blend 24 px into the new area and match its tone to the original.
        try:
            from ideogram4.snapback import diff_snapback

            img = diff_snapback(
                img, ref, mask=outpaint_mask, change_thr=255, blur=0, feather=24, shade_match=True,
            )
            print("[ideogram] outpaint snapback done", flush=True)
        except Exception as exc:
            print(f"ERROR outpaint snapback failed: {type(exc).__name__}: {exc}", flush=True)
            return 5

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
