"""Qwen-Image-Edit-2511 helper (runs in engines/venv_qwen).

    python engine_qwen_edit.py --in in.png --out out.png --prompt "..." --weights-dir DIR
                               [--steps 40] [--seed 0] [--guidance 4.0] [--quant nf4|bf16]
                               [--device cuda]

Loads Qwen/Qwen-Image-Edit-2511 from ``--weights-dir`` (diffusers layout) with
QwenImageEditPlusPipeline.  The 20B MMDiT transformer is quantized to 4-bit NF4 with
bitsandbytes (diffusers ``PipelineQuantizationConfig``) so it runs on a 32 GB card
(bf16 transformer = 41 GB does not fit); ``enable_model_cpu_offload`` keeps one component
(Qwen2.5-VL-7B text encoder bf16 16.6 GB -> quantized transformer ~12 GB -> VAE) on the GPU
at a time.  The sampler settings are the model card's: 40 steps, ``true_cfg_scale`` 4.0,
``guidance_scale`` 1.0, negative prompt " ".  The pipeline generates at the input aspect
ratio at about 1 MP (``calculate_dimensions(1024*1024, aspect)``); the helper resizes the
result back to the input image's size.  Prints ``PROGRESS <0..1> <text>`` lines and
``ERROR <text>`` on failure.
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def progress(value: float, phase: str) -> None:
    print(f"PROGRESS {min(1.0, max(0.0, value)):.4f} {phase}", flush=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Qwen-Image-Edit-2511 instruction-driven image edit")
    ap.add_argument("--in", dest="inp", required=True, help="input image (PNG/JPEG/...)")
    ap.add_argument("--out", required=True, help="output PNG")
    ap.add_argument("--prompt", required=True, help="the edit instruction")
    ap.add_argument("--weights-dir", dest="weights_dir", required=True, help="local diffusers-layout folder")
    ap.add_argument("--steps", type=int, default=40, help="sampling steps (the card's value is 40)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=4.0, help="true_cfg_scale (the card's value is 4.0)")
    ap.add_argument("--quant", default="nf4", choices=("nf4", "bf16"),
                    help="transformer quantization: nf4 (bitsandbytes 4-bit, default) or bf16 (needs >41 GB VRAM)")
    ap.add_argument("--lora", default="",
                    help="path to a LoRA safetensors for the transformer (diffusers/PEFT keys, e.g. the "
                         "fal Multiple Angles LoRA); loaded with pipe.load_lora_weights")
    ap.add_argument("--lora-strength", dest="lora_strength", type=float, default=1.0,
                    help="LoRA adapter weight via set_adapters (the Multiple Angles LoRA: 0.8-1.0, start 0.9)")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def _quant_config(torch, quant: str):
    """PipelineQuantizationConfig for the transformer (None = bf16)."""
    if quant != "nf4":
        return None
    from diffusers import PipelineQuantizationConfig

    # Critical layers stay in bfloat16: NF4 on transformer_blocks.0.img_mod (the timestep
    # modulation of the first block) and proj_out destroys the output (noisy/mottled images).
    # Same skip list as the pre-quantized reference build (toandev/Qwen-Image-Edit-2511-4bit).
    # Also note: the HF discussion on Qwen-Image-Edit says "you have to skip the
    # transformer_blocks.0.img_mod layer or you will get degradation".
    return PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": torch.bfloat16,
            "bnb_4bit_use_double_quant": True,
            "llm_int8_enable_fp32_cpu_offload": False,
            "llm_int8_skip_modules": ["transformer_blocks.0.img_mod", "proj_out"],
        },
        components_to_quantize=["transformer"],
    )


def main(argv: list[str] | None = None) -> int:
    a = _parse_args(argv)
    try:
        import torch
        from PIL import Image
        from diffusers import QwenImageEditPlusPipeline
    except Exception as exc:  # pragma: no cover - broken venv
        print(f"ERROR diffusers import failed: {type(exc).__name__}: {exc}", flush=True)
        return 2

    if not os.path.isdir(a.weights_dir):
        print(f"ERROR weights folder not found: {a.weights_dir}", flush=True)
        return 2
    try:
        ref = Image.open(a.inp).convert("RGB")
    except Exception as exc:
        print(f"ERROR could not open input image: {exc}", flush=True)
        return 2
    steps = max(1, int(a.steps or 40))
    print(
        f"[qwen] input {ref.width}x{ref.height}, quant {a.quant}, steps {steps}, seed {a.seed}, "
        f"true_cfg_scale {a.guidance:g}, lora {os.path.basename(a.lora) if a.lora else 'none'} "
        f"@{a.lora_strength:g}",
        flush=True,
    )

    progress(0.05, "loading Qwen-Image-Edit-2511")
    t0 = time.time()
    try:
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            a.weights_dir,
            torch_dtype=torch.bfloat16,
            quantization_config=_quant_config(torch, a.quant),
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_model_cpu_offload()
    except Exception as exc:
        print(f"ERROR Qwen-Image-Edit load failed: {type(exc).__name__}: {exc}", flush=True)
        return 3
    load_s = time.time() - t0
    print(f"[qwen] model ready in {load_s:.1f}s (quant={a.quant}, device={a.device})", flush=True)

    if a.lora:
        if not os.path.isfile(a.lora):
            print(f"ERROR LoRA file not found: {a.lora}", flush=True)
            return 3
        progress(0.30, f"loading LoRA {os.path.basename(a.lora)}")
        try:
            # diffusers PEFT path: attaches LoRA adapters to the (possibly 4-bit) transformer Linears;
            # set_adapters scales them (0.8-1.0 for the Multiple Angles LoRA, 0.9 recommended)
            pipe.load_lora_weights(a.lora, adapter_name="adapter")
            pipe.set_adapters(["adapter"], adapter_weights=[float(a.lora_strength)])
        except Exception as exc:
            print(f"ERROR LoRA load failed: {type(exc).__name__}: {exc}", flush=True)
            return 3
        print(f"[qwen] LoRA {os.path.basename(a.lora)} active at strength {a.lora_strength:g}", flush=True)

    state = {"last": -1}

    def _on_step(p, step, timestep, callback_kwargs):
        if step != state["last"]:
            state["last"] = step
            progress(0.35 + 0.55 * (step + 1) / steps, f"step {step + 1}/{steps}")
        return callback_kwargs

    progress(0.35, f"generating ({steps} steps)")
    t1 = time.time()
    try:
        with torch.inference_mode():
            gen = torch.Generator(device="cpu").manual_seed(int(a.seed))
            out = pipe(
                image=[ref],
                prompt=a.prompt,
                negative_prompt=" ",
                num_inference_steps=steps,
                true_cfg_scale=float(a.guidance),
                guidance_scale=1.0,
                num_images_per_prompt=1,
                generator=gen,
                callback_on_step_end=_on_step,
            )
    except Exception as exc:
        print(f"ERROR Qwen-Image-Edit generation failed: {type(exc).__name__}: {exc}", flush=True)
        return 5
    if not out.images:
        print("ERROR Qwen-Image-Edit returned no image", flush=True)
        return 5
    img = out.images[0].convert("RGB")
    if img.size != ref.size:
        img = img.resize(ref.size, Image.LANCZOS)
    gen_s = time.time() - t1
    try:
        peak_mib = int(torch.cuda.max_memory_allocated() / 2**20)
    except Exception:  # pragma: no cover
        peak_mib = 0

    progress(0.95, "saving")
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    img.save(a.out, format="PNG")
    print(
        f"[qwen] wrote {a.out} ({img.width}x{img.height}) in {gen_s:.1f}s "
        f"(load {load_s:.1f}s, total {time.time() - t0:.1f}s, peak_vram {peak_mib} MiB)",
        flush=True,
    )
    progress(1.0, "done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
