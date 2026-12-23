#!/usr/bin/env python
"""Set up the heavy video-SR engines in their own venvs under ``engines/``.

The main app venv (torch 2.12, Python 3.14) cannot host these engines: each one
pins its own torch/diffusers generation and Python version.  This script gives
every engine its own isolated venv + code folder + weights, all inside
``engines/`` (gitignored), driven by the same ``uv`` that builds the launcher.

Engines
-------
  relayvsr   RelayVSR x4        (Apache-2.0)  "RazorNext" in FFmpeg Forge
  vosr       VOSR 2.0           (Apache-2.0)  "VisionNext" in FFmpeg Forge
  kandinsky  Kandinsky-6-SR     (MIT)         "Kandinsky Upscaler"
  ltx        LTX-2.5 via WanGP  (LTX-2 / WanGP Community licences)
  ideogram   Ideogram 4.6 edit  (Ideogram Non-Commercial)  image edit + Outpaint LoRA
  qwen       Qwen-Image-Edit-2511 (Apache-2.0)  image edit (NF4 transformer)

Layout (created here)::

    engines/
      venv_<engine>/        Python + pinned wheels per engine
      apps/<engine>/        engine code + weights
      python/               uv-managed Python interpreters
      cache/uv/             shared uv download cache

Usage::

    python engines/setup_engines.py                 # all engines, with weights
    python engines/setup_engines.py relayvsr vosr   # selected engines
    python engines/setup_engines.py --skip-weights  # venv + code only
    python engines/setup_engines.py --status        # print what is installed

Only the Python standard library is used, so the main app interpreter can run it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

# AIVE_ENGINES_DIR lets the launcher install engines into its data folder
# (%LOCALAPPDATA%/ai-video-enhancer/engines) instead of the repo; the adapters
# (helpers/) always run from the app's own engines/helpers folder.
ENGINES_DIR = Path(os.environ.get("AIVE_ENGINES_DIR") or Path(__file__).resolve().parent)
REPO_ROOT = Path(__file__).resolve().parent.parent
PY_DIR = ENGINES_DIR / "python"
UV_CACHE = ENGINES_DIR / "cache" / "uv"
APPS = ENGINES_DIR / "apps"

# -- pinned sources (same revisions FFmpeg Forge's installers use) -------------

RELAYVSR_REPO = "https://github.com/kopperx/RelayVSR/archive/e856773350f53036d825404c9ea9228e6dffadca.zip"
RELAYVSR_HF = "kopper/RelayVSR"
RELAYVSR_REV = "d43dc5545f9a3bd1c7730b68ebff4ab1f9199bd1"
RELAYVSR_FILES = ["wan.safetensors", "flash.safetensors"]

VOSR_REPO = "https://github.com/cswry/VOSR/archive/516f292b99cf23c76fdc33351e86dc4f97711fe8.zip"
VOSR_HF = "CSWRY/VOSR"
VOSR_FILES = [
    "VOSR2/args.json",
    "VOSR2/checkpoints/ema_model.safetensors",
    "Qwen-Image-vae-2d/config.json",
    "Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors",
    "torch_cache/checkpoints/dinov2_vitl14_pretrain.pth",
]

KANDINSKY_PKG = (
    "kandinsky-6-sr @ "
    "https://github.com/kandinskylab/kandinsky-6-sr/archive/6544fab5c606f0404246fb142b5bbd5fea89ba10.zip"
)
KANDINSKY_HF = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
KANDINSKY_IMAGESR_PKG = (
    "kandinsky-image-sr @ git+https://github.com/kandinskylab/kandinsky-image-sr"
    "@f8119222e190be41486adda7c5153751c198ff39"
)
KANDINSKY_IMAGESR_HF = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"

AUDIOSR_HF = ("haoheliu/audiosr_basic", "haoheliu/audiosr_speech")

# DeFormer (facebook/DeFormer): 12-stem separator, an alternative to Demucs. Installed with
# --no-deps because it declares numpy>=1.24 while AudioSR pins numpy<=1.23.5 (the code only
# needs torch/torchaudio/soundfile, all present in venv_audio).
DEFORMER_PKG = "deformer @ git+https://github.com/facebookresearch/DeFormer@479901744958475bca09d0c1e52ae088752fb056"
DEFORMER_HF = "facebook/DeFormer"
DEFORMER_FILES = ("deformer_m.pt", "deformer_s.pt", "deformer_paper.pt", "deformer_paper_adv.pt")

# Overtone (mrfakename/overtone): 48 kHz stereo bandwidth extension / codec restoration.
# Needs numpy>=1.24 while AudioSR pins numpy<=1.23.5, so it gets its own venv
# (engines/venv_overtone) instead of sharing venv_audio.
OVERTONE_PKG = (
    "overtone @ git+https://github.com/fakerybakery/overtone.git"
    "@61fa5b7069d7b17a7230debda6c37b4e92a8534e"
)
OVERTONE_HF = "mrfakename/overtone"
OVERTONE_FILES = (
    "overtone-base.safetensors", "overtone-base.json",
    "overtone-small.safetensors", "overtone-small.json",
)

WANGP_REPO = "https://github.com/deepbeepmeep/WanGP/archive/5c3d1d9eff572128397cd26bcc5d6adaca38549a.zip"

# Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev): 9.3B flow-matching DiT image editing /
# generation (text encoder Qwen3-VL-8B, 12 steps, no CFG).  The repo is GATED on Hugging Face
# (accept the licence on the model page + `hf auth login`); the bf16 repo is 38 GB (text
# encoder 16.3 GB + DiT 18.6 GB -> does not fit a 32 GB card), the fp8 (21 GB) and nf4
# (14 GB) repos do.  Default: fp8; AIVE_IDEOGRAM_VARIANT=nf4 fetches nf4 instead.
IDEOGRAM_PKG = (
    "ideogram-4-6 @ git+https://github.com/ideogram-oss/ideogram4.6"
    "@8d4685de27e2ba222dee8c757842c923f4cbb67d"
)
IDEOGRAM_HF = {"fp8": "ideogram-ai/Ideogram-4.6-dev-fp8", "nf4": "ideogram-ai/Ideogram-4.6-dev-nf4"}
# Outpaint LoRA for the image widescreen mode "ideogram_outpaint" (ausboss; public, non-commercial
# licence of the base model). rank 32 / alpha 32, 212 MB.
IDEOGRAM_OUTPAINT_HF = "ausboss/Ideogram-4.6-Dev-Outpaint-LoRA"
IDEOGRAM_OUTPAINT_LORA = "ideogram-4.6-dev-outpaint.safetensors"
IDEOGRAM_PATTERNS = (
    "model_index.json", "scheduler/*", "transformer/*", "vae/*", "text_encoder/*", "tokenizer/*",
)

PYPI = "https://pypi.org/simple"
TORCH_CU128 = "https://download.pytorch.org/whl/cu128"
TORCH_CU130 = "https://download.pytorch.org/whl/cu130"

ENGINES = ("relayvsr", "vosr", "kandinsky", "ltx", "audio", "overtone", "diffusion", "ideogram", "qwen")

# Qwen-Image-Edit-2511 (Qwen/Qwen-Image-Edit-2511, Apache-2.0, public, no licence gate): 20B
# MMDiT image editing from a text instruction.  BF16 weights are 57.7 GB (transformer 40.9 GB +
# Qwen2.5-VL-7B text encoder 16.6 GB + VAE 0.25 GB) -- too big for a 32 GB card in BF16, so the
# helper quantizes the transformer to 4-bit NF4 with bitsandbytes (diffusers
# PipelineQuantizationConfig) and offloads the components one at a time.
QWEN_ANGLES_HF = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
QWEN_ANGLES_LORA = "qwen-image-edit-2511-multiple-angles-lora.safetensors"
QWEN_EDIT_HF = "Qwen/Qwen-Image-Edit-2511"
QWEN_EDIT_PATTERNS = (
    "model_index.json",
    "scheduler/*",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-0000*.safetensors",
    "text_encoder/*.json",
    # the text encoder is SHARDED (model.safetensors.index.json + model-0000N-of-00004.safetensors):
    # a plain "text_encoder/model.safetensors" pattern matches nothing and silently skips 16.6 GB
    "text_encoder/model*.safetensors",
    "tokenizer/*",
    "processor/*",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


# -- helpers -------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[engines] {msg}", flush=True)


def find_uv() -> str:
    for cand in (os.environ.get("AIVE_UV"), str(REPO_ROOT / "packaging" / "build" / "uv.exe")):
        if cand and Path(cand).exists():
            return cand
    found = shutil.which("uv")
    if found:
        return found
    raise SystemExit("uv not found: set AIVE_UV or put uv.exe in packaging/build/")


def uv_env() -> dict:
    env = os.environ.copy()
    env.update(
        UV_PYTHON_INSTALL_DIR=str(PY_DIR),
        UV_CACHE_DIR=str(UV_CACHE),
        UV_PYTHON_PREFERENCE="only-managed",
        UV_LINK_MODE="copy",
        HF_HUB_DISABLE_SYMLINKS_WARNING="1",
        # plain HTTPS downloads: the xet transfer backend stalled on a 6 GB file
        HF_HUB_DISABLE_XET=os.environ.get("HF_HUB_DISABLE_XET", "1"),
        PYTHONIOENCODING="utf-8",
    )
    return env


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None, check: bool = True) -> int:
    log("run: " + " ".join(str(c) for c in cmd[:6]) + (" ..." if len(cmd) > 6 else ""))
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env or uv_env())
    if check and proc.returncode != 0:
        raise SystemExit(f"command failed (rc={proc.returncode}): {' '.join(str(c) for c in cmd[:4])}")
    return proc.returncode


def venv_dir(engine: str) -> Path:
    return ENGINES_DIR / f"venv_{engine}"


def venv_python(engine: str) -> Path:
    return venv_dir(engine) / "Scripts" / "python.exe"


def ensure_venv(engine: str, py: str) -> Path:
    """Create ``engines/venv_<engine>`` with a uv-managed Python if missing."""
    vp = venv_python(engine)
    if vp.exists():
        log(f"{engine}: venv exists ({venv_dir(engine)})")
        return vp
    uv = find_uv()
    log(f"{engine}: creating Python {py} venv ...")
    run([uv, "python", "install", "--no-bin", py])
    run([uv, "venv", "--python", py, "--seed", str(venv_dir(engine))])
    if not vp.exists():
        raise SystemExit(f"{engine}: venv python missing after creation: {vp}")
    return vp


def pip(engine: str, *args: str, index: str | None = None, extra_index: str | None = None) -> None:
    uv = find_uv()
    cmd = [uv, "pip", "install", "--python", str(venv_python(engine))]
    if index:
        cmd += ["--index-url", index]
    if extra_index:
        cmd += ["--extra-index-url", extra_index, "--index-strategy", "unsafe-best-match"]
    cmd += list(args)
    run(cmd)


def fetch_zip(url: str, dest: Path) -> None:
    """Download a GitHub source archive and extract it into ``dest`` (top dir stripped)."""
    if (dest / ".source").exists():
        log(f"code present: {dest}")
        return
    tmp = dest.parent / (dest.name + ".zip")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp) as zf:
        names = zf.namelist()
        top = names[0].split("/")[0] + "/"
        for info in zf.infolist():
            if not info.filename.startswith(top) or info.is_dir():
                continue
            rel = info.filename[len(top):]
            if not rel:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    tmp.unlink(missing_ok=True)
    (dest / ".source").write_text(url + "\n", encoding="utf-8")
    log(f"code ready: {dest}")


def hf_files(engine: str, repo: str, files: list[str], local_dir: Path, revision: str | None = None) -> None:
    """Download Hugging Face files into ``local_dir`` using the engine's own venv."""
    code = (
        "from huggingface_hub import hf_hub_download\n"
        f"for f in {files!r}:\n"
        f"    p = hf_hub_download({repo!r}, f, revision={revision!r}, local_dir={str(local_dir)!r})\n"
        "    print('ok', p)\n"
    )
    run([str(venv_python(engine)), "-c", code], cwd=local_dir if local_dir.exists() else None)


def _dotenv_token() -> str | None:
    """HF_TOKEN from the project's uncommitted .env file (used for gated repos), if present."""
    envf = REPO_ROOT / ".env"
    if not envf.is_file():
        return None
    try:
        lines = envf.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            val = val.strip().strip('"').strip("'")
            if val:
                return val
    return None


# -- engine installers ----------------------------------------------------------


def install_relayvsr(with_weights: bool) -> None:
    vp = ensure_venv("relayvsr", "3.12")
    pip("relayvsr", "torch==2.10.0", index=TORCH_CU128)
    pip("relayvsr", "diffusers==0.37.1", "accelerate>=1.0,<2", "einops>=0.8", "av>=17,<19",
        "safetensors>=0.6", "numpy>=1.26", "pillow>=10", "huggingface_hub")
    # optional: faster attention kernels on Windows; RelayVSR falls back to SDPA without it
    run([find_uv(), "pip", "install", "--python", str(vp), "triton-windows>=3.6,<3.7"], check=False)
    app = APPS / "relayvsr"
    fetch_zip(RELAYVSR_REPO, app)
    if with_weights:
        weights = app / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        hf_files("relayvsr", RELAYVSR_HF, RELAYVSR_FILES, weights, RELAYVSR_REV)


def install_vosr(with_weights: bool) -> None:
    vp = ensure_venv("vosr", "3.12")
    pip("vosr", "torch==2.10.0", "torchvision==0.25.0", index=TORCH_CU128)
    pip("vosr", "diffusers==0.35.0", "fairscale==0.4.13", "einops", "timm", "safetensors",
        "pillow", "numpy", "tqdm", "huggingface_hub", "accelerate", "opencv-python")
    app = APPS / "vosr"
    fetch_zip(VOSR_REPO, app)
    if with_weights:
        ckpts = app / "preset" / "ckpts"
        ckpts.mkdir(parents=True, exist_ok=True)
        hf_files("vosr", VOSR_HF, VOSR_FILES, ckpts)
        # DINOv2-L code + weights through torch.hub (lands in preset/ckpts/torch_cache)
        code = (
            "import torch\n"
            "torch.hub.set_dir('preset/ckpts/torch_cache')\n"
            "m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14', trust_repo=True)\n"
            "print('DINOv2 ready')\n"
        )
        run([str(vp), "-c", code], cwd=app)


def install_kandinsky(with_weights: bool) -> None:
    vp = ensure_venv("kandinsky", "3.12")
    pip("kandinsky", "torch==2.10.0", "torchvision==0.25.0", index=TORCH_CU128)
    run([find_uv(), "pip", "install", "--python", str(vp), "triton-windows>=3.6,<3.7"], check=False)
    pip("kandinsky", KANDINSKY_PKG)
    # Kandinsky ImageSR 2.0 Flash: one-step image SR applied per video frame
    pip("kandinsky", KANDINSKY_IMAGESR_PKG)
    app = APPS / "kandinsky"
    app.mkdir(parents=True, exist_ok=True)
    if with_weights:
        hf_home = app / "hf"
        hf_home.mkdir(parents=True, exist_ok=True)
        env = uv_env()
        env["HF_HOME"] = str(hf_home)
        code = (
            "from huggingface_hub import snapshot_download\n"
            f"print(snapshot_download({KANDINSKY_HF!r}))\n"
            f"print(snapshot_download({KANDINSKY_IMAGESR_HF!r}, allow_patterns=['model_index.json', 'transformer/*', 'vae/*']))\n"
        )
        run([str(vp), "-c", code], cwd=app, env=env)


# SDXL "HiRes Fix" detail pass (tiled img2img at low denoise, Ultimate SD Upscale style):
# the ungated SDXL base 1.0 fp16 variant (~7 GB). SD 3.5 is gated on Hugging Face
# (license acceptance + token) so it is not downloaded automatically.
SDXL_HF = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_PATTERNS = (
    "model_index.json", "scheduler/*",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
    "tokenizer/*", "tokenizer_2/*",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
)

LTX_LORA_HF = "DeepBeepMeep/LTX-2"
LTX_OUTPAINT_LORA = "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"
# Refine Details IC-LoRA used by the LTX-2.5 upscale (ltx25_x2, WanGP method ltx25_refine)
LTX_REFINE_LORA = "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors"


def install_ltx(with_weights: bool) -> None:
    vp = ensure_venv("ltx", "3.11")
    pip("ltx", "torch==2.10.0", "torchvision==0.25.0", "torchaudio==2.10.0", index=TORCH_CU130)
    app = APPS / "wangp"
    fetch_zip(WANGP_REPO, app)
    pip("ltx", "-r", str(app / "requirements.txt"))
    run([find_uv(), "pip", "install", "--python", str(vp), "triton-windows>=3.6,<3.7"], check=False)
    if with_weights:
        log("ltx: WanGP downloads the LTX-2.5 model files itself on the first upscale run")
        # IC-LoRAs (WanGP lora_dir "ltx2"): In-Outpainting (widescreen ltx_outpaint mode) and
        # Refine Details (LTX-2.5 upscale ltx25_x2 -> WanGP method ltx25_refine)
        lora_dir = app / "loras" / "ltx2"
        lora_dir.mkdir(parents=True, exist_ok=True)
        env = uv_env()
        env["HF_HOME"] = str(app / "hf")
        for lora in (LTX_OUTPAINT_LORA, LTX_REFINE_LORA):
            code = (
                "from huggingface_hub import hf_hub_download\n"
                f"print('ok', hf_hub_download({LTX_LORA_HF!r}, {lora!r}, local_dir={str(lora_dir)!r}))\n"
            )
            run([str(vp), "-c", code], cwd=app, env=env)


def install_diffusion(with_weights: bool) -> None:
    """SDXL HiRes Fix engine: diffusers + the SDXL base 1.0 fp16 pipeline (~7 GB).

    The streaming helper (engines/helpers/engine_stream.py --engine sdxl) runs
    inside this venv: Lanczos xN, then tiled SDXL img2img at low denoise.
    """
    vp = ensure_venv("diffusion", "3.12")
    pip("diffusion", "torch==2.10.0", "torchvision==0.25.0", "torchaudio==2.10.0", index=TORCH_CU128)
    pip("diffusion", "diffusers==0.35.2", "transformers==4.57.6", "accelerate>=1.0", "safetensors>=0.4.5",
        "huggingface-hub>=0.34,<1", "pillow>=10", "numpy>=1.24,<3")
    app = APPS / "diffusion"
    app.mkdir(parents=True, exist_ok=True)
    if with_weights:
        env = uv_env()
        env["HF_HOME"] = str(app / "hf")
        code = (
            "from huggingface_hub import snapshot_download\n"
            f"print(snapshot_download({SDXL_HF!r}, allow_patterns={list(SDXL_PATTERNS)!r}, "
            f"local_dir={str(app / 'sdxl-base')!r}))\n"
        )
        run([str(vp), "-c", code], cwd=app, env=env)


def install_audio(with_weights: bool) -> None:
    """Audio engine: Demucs (stem separation) + AudioSR (48 kHz super-resolution).

    Python 3.11 is required: AudioSR 0.0.7 pins numpy<=1.23.5, librosa==0.9.2 and
    transformers==4.30.2 (numpy 1.23.5 has no cp312+ wheels).  torchaudio 2.10 matches
    torch 2.10; the app venv (torch 2.12 / py3.14) cannot load torchaudio at all.
    """
    vp = ensure_venv("audio", "3.11")
    pip("audio", "torch==2.10.0", "torchaudio==2.10.0", "torchvision==0.25.0", index=TORCH_CU128)
    pip("audio", "demucs")
    pip("audio", "audiosr")
    # audiosr's utilities import matplotlib but it is not declared; pin numpy so the
    # resolver cannot bump it past audiosr's numpy<=1.23.5
    pip("audio", "numpy==1.23.5", "matplotlib")
    # librosa 0.9.2 (pinned by audiosr) imports pkg_resources, removed in setuptools >= 81
    pip("audio", "setuptools<81")
    # DeFormer stem separator (alternative to Demucs); --no-deps keeps audiosr's numpy pin
    pip("audio", "--no-deps", DEFORMER_PKG)
    app = APPS / "audio"
    app.mkdir(parents=True, exist_ok=True)
    if with_weights:
        hf_home = app / "hf"
        hf_home.mkdir(parents=True, exist_ok=True)
        env = uv_env()
        env["HF_HOME"] = str(hf_home)
        code = (
            "from huggingface_hub import hf_hub_download\n"
            f"for repo in {AUDIOSR_HF!r}:\n"
            "    print('ok', hf_hub_download(repo, 'pytorch_model.bin'))\n"
        )
        run([str(vp), "-c", code], cwd=app, env=env)
        deformer_dir = app / "deformer"
        deformer_dir.mkdir(parents=True, exist_ok=True)
        code = (
            "from huggingface_hub import hf_hub_download\n"
            f"for f in {DEFORMER_FILES!r}:\n"
            f"    print('ok', hf_hub_download({DEFORMER_HF!r}, f, local_dir={str(deformer_dir)!r}))\n"
        )
        run([str(vp), "-c", code], cwd=app, env=env)


def install_overtone(with_weights: bool) -> None:
    """Overtone audio engine: 48 kHz stereo bandwidth extension in its own venv.

    Python 3.12 + torch 2.10 (cu128) — overtone needs numpy>=1.24 while AudioSR in
    venv_audio pins numpy<=1.23.5, so it gets a separate venv.  Checkpoints are
    ~100 MB (base 61.6 MB + small 37.4 MB), ungated, Apache-2.0.
    """
    vp = ensure_venv("overtone", "3.12")
    pip("overtone", "torch==2.10.0", index=TORCH_CU128)
    pip("overtone", OVERTONE_PKG)
    app = APPS / "overtone"
    app.mkdir(parents=True, exist_ok=True)
    if with_weights:
        env = uv_env()
        env["HF_HOME"] = str(app / "hf")
        code = (
            "from huggingface_hub import hf_hub_download\n"
            f"for f in {OVERTONE_FILES!r}:\n"
            f"    print('ok', hf_hub_download({OVERTONE_HF!r}, f, local_dir={str(app)!r}))\n"
        )
        run([str(vp), "-c", code], cwd=app, env=env)


def install_qwen(with_weights: bool) -> None:
    """Qwen-Image-Edit-2511 engine (20B MMDiT + Qwen2.5-VL-7B text encoder) in its own venv.

    Python 3.12 + torch 2.12.1 (cu130) + diffusers 0.43 (QwenImageEditPlusPipeline) +
    bitsandbytes (4-bit NF4 transformer).  Weights are public (Apache-2.0).
    """
    vp = ensure_venv("qwen", "3.12")
    pip("qwen", "torch==2.12.1", "torchvision==0.27.1", index=TORCH_CU130)
    # diffusers 0.43 needs huggingface-hub >= 1.32 (do not pin hub < 1 here)
    pip("qwen", "diffusers==0.43.0", "transformers==5.27.1", "accelerate==1.16.0", "safetensors==0.8.0",
        "bitsandbytes>=0.48", "peft>=0.15", "pillow>=10", "numpy>=1.24,<3")
    app = APPS / "qwen"
    app.mkdir(parents=True, exist_ok=True)
    if not with_weights:
        return
    env = uv_env()
    env["HF_HOME"] = str(app / "hf")
    code = (
        "from huggingface_hub import snapshot_download\n"
        f"print(snapshot_download({QWEN_EDIT_HF!r}, allow_patterns={list(QWEN_EDIT_PATTERNS)!r}, "
        f"local_dir={str(app / 'weights')!r}))\n"
    )
    run([str(vp), "-c", code], cwd=app, env=env)
    # Multiple Angles LoRA (fal, public, Apache-2.0, 295 MB): camera-view control for the
    # "Qwen-Image-Edit 2511 — Multiple Angles LoRA" selector option.
    lora_dir = app / "loras"
    lora_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "from huggingface_hub import hf_hub_download\n"
        f"print('ok', hf_hub_download({QWEN_ANGLES_HF!r}, {QWEN_ANGLES_LORA!r}, local_dir={str(lora_dir)!r}))\n"
    )
    run([str(vp), "-c", code], cwd=app, env=env)


def install_ideogram(with_weights: bool) -> None:
    """Ideogram 4.6 dev image-edit engine (9.3B flow-matching DiT) in its own venv.

    Python 3.12 + torch 2.12.1 (cu130) + transformers 5.x (Qwen3-VL text encoder) +
    bitsandbytes / peft (nf4 weights, magic-prompt LoRA).  Weights are gated on Hugging
    Face: accept the licence on the model page and run ``hf auth login`` (or set HF_TOKEN)
    before the weight step, otherwise the download fails with a GatedRepoError.
    """
    vp = ensure_venv("ideogram", "3.12")
    pip("ideogram", "torch==2.12.1", "torchvision==0.27.1", index=TORCH_CU130)
    pip("ideogram", IDEOGRAM_PKG)
    app = APPS / "ideogram"
    app.mkdir(parents=True, exist_ok=True)
    if not with_weights:
        return
    variant = os.environ.get("AIVE_IDEOGRAM_VARIANT", "fp8").strip().lower()
    if variant not in IDEOGRAM_HF:
        variant = "fp8"
    repo = IDEOGRAM_HF[variant]
    dest = app / variant
    # Resolve the login token with the user's DEFAULT Hugging Face home first: the download below
    # points HF_HOME at the app dir, where `hf auth login`'s token (stored_tokens / token under
    # ~/.cache/huggingface) is not visible -- only HF_TOKEN would be. The token is captured from
    # stdout and passed via the environment (never printed, never in a logged command line).
    tok = subprocess.run(
        [str(vp), "-c", "from huggingface_hub import get_token; print(get_token() or '')"],
        capture_output=True, text=True, env=uv_env(),
    ).stdout.strip()
    if not tok:
        tok = _dotenv_token() or ""  # the project's uncommitted .env may carry HF_TOKEN
    if not tok:
        raise SystemExit(
            "Ideogram 4.6 weights are gated on Hugging Face: accept the licence at "
            f"https://huggingface.co/{repo} , then run `hf auth login` (or set HF_TOKEN) "
            "and re-run: python engines/setup_engines.py ideogram"
        )
    env = uv_env()
    env["HF_HOME"] = str(app / "hf")
    env["HF_TOKEN"] = tok
    code = (
        "import sys\n"
        "from huggingface_hub import snapshot_download\n"
        f"repo = {repo!r}\n"
        f"print(snapshot_download(repo, allow_patterns={list(IDEOGRAM_PATTERNS)!r}, "
        f"local_dir={str(dest)!r}))\n"
    )
    run([str(vp), "-c", code], cwd=app, env=env)
    # The Outpaint LoRA (public repo, no licence gate): widescreen mode "ideogram_outpaint" on the
    # Image tab.  It is an adapter of the weights above, so it is fetched with them.
    lora_dir = app / "loras" / "outpaint"
    lora_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "from huggingface_hub import hf_hub_download\n"
        f"print('ok', hf_hub_download({IDEOGRAM_OUTPAINT_HF!r}, {IDEOGRAM_OUTPAINT_LORA!r}, "
        f"local_dir={str(lora_dir)!r}))\n"
    )
    run([str(vp), "-c", code], cwd=app, env=env)


INSTALLERS = {
    "relayvsr": install_relayvsr,
    "vosr": install_vosr,
    "kandinsky": install_kandinsky,
    "ltx": install_ltx,
    "audio": install_audio,
    "overtone": install_overtone,
    "diffusion": install_diffusion,
    "ideogram": install_ideogram,
    "qwen": install_qwen,
}


# -- status ---------------------------------------------------------------------


def engine_ready(engine: str) -> bool:
    vp = venv_python(engine)
    if not vp.exists():
        return False
    if engine == "relayvsr":
        app = APPS / "relayvsr"
        return (app / "refvsr_inference").exists() and (app / "weights" / "wan.safetensors").exists() and (app / "weights" / "flash.safetensors").exists()
    if engine == "vosr":
        app = APPS / "vosr"
        return (app / "inference_vosr_onestep.py").exists() and (app / "preset" / "ckpts" / "VOSR2" / "checkpoints" / "ema_model.safetensors").exists()
    if engine == "kandinsky":
        hf = APPS / "kandinsky" / "hf" / "hub"
        return hf.exists() and any(p.name.startswith("models--kandinskylab--Kandinsky-6.0") for p in hf.iterdir())
    if engine == "ltx":
        return (APPS / "wangp" / "wgp.py").exists()
    if engine == "diffusion":
        sp = venv_dir("diffusion") / "Lib" / "site-packages"
        base = APPS / "diffusion" / "sdxl-base"
        return (
            (sp / "diffusers").exists()
            and (base / "model_index.json").exists()
            and (base / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
            and (base / "vae" / "diffusion_pytorch_model.fp16.safetensors").exists()
        )
    if engine == "overtone":
        sp = venv_dir("overtone") / "Lib" / "site-packages"
        app = APPS / "overtone"
        return (
            (sp / "overtone").exists()
            and (app / "overtone-base.safetensors").exists()
            and (app / "overtone-base.json").exists()
        )
    if engine == "ideogram":
        sp = venv_dir("ideogram") / "Lib" / "site-packages"
        app = APPS / "ideogram"
        return (sp / "ideogram4").exists() and any(
            (app / v / "transformer").is_dir() and (app / v / "text_encoder").is_dir() for v in ("fp8", "nf4")
        )
    if engine == "qwen":
        sp = venv_dir("qwen") / "Lib" / "site-packages"
        w = APPS / "qwen" / "weights"
        return (
            (sp / "diffusers").exists()
            and (w / "model_index.json").is_file()
            and (w / "transformer" / "config.json").is_file()
            and (
                (w / "text_encoder" / "model.safetensors.index.json").is_file()
                or (w / "text_encoder" / "model.safetensors").is_file()
            )
            and any((w / "text_encoder").glob("model*.safetensors"))
            and (w / "vae" / "diffusion_pytorch_model.safetensors").is_file()
        )
    if engine == "audio":
        hf = APPS / "audio" / "hf" / "hub"
        sp = venv_dir("audio") / "Lib" / "site-packages"
        return (
            hf.exists()
            and any(p.name.startswith("models--haoheliu--audiosr_basic") for p in hf.iterdir())
            and (sp / "audiosr").exists()
            and (sp / "demucs").exists()
            and (sp / "deformer").exists()
            and (APPS / "audio" / "deformer" / "deformer_m.pt").exists()
        )
    return False


def print_status() -> None:
    for eng in ENGINES:
        vp = venv_python(eng)
        state = "ready" if engine_ready(eng) else ("venv only" if vp.exists() else "not installed")
        size = ""
        vd = venv_dir(eng)
        if vd.exists():
            size = f" ({sum(f.stat().st_size for f in vd.rglob('*') if f.is_file()) / 2**30:.1f} GB venv)"
        log(f"{eng:10s} {state}{size}")
    if (APPS / "wangp").exists():
        log("note: LTX-2.5 model files are downloaded by WanGP on first use")


def main() -> int:
    ap = argparse.ArgumentParser(description="Set up the heavy video-SR engines under engines/")
    ap.add_argument("engines", nargs="*", choices=list(ENGINES), help="engines to set up (default: all)")
    ap.add_argument("--skip-weights", action="store_true", help="install venv + code only, skip multi-GB weights")
    ap.add_argument("--status", action="store_true", help="print installation status and exit")
    args = ap.parse_args()
    if args.status:
        print_status()
        return 0
    selected = args.engines or list(ENGINES)
    t0 = time.time()
    for eng in selected:
        log(f"==== {eng} ====")
        INSTALLERS[eng](with_weights=not args.skip_weights)
        log(f"==== {eng} done ({time.time() - t0:.0f}s total) ====")
    print_status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
