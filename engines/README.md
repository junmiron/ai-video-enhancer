# engines/ — heavy video-SR engines in their own venvs

The app's own venv (torch 2.12, Python 3.14) cannot host the big diffusion
video-super-resolution engines: each pins its own torch/diffusers generation and
Python version. They therefore live here, each in its own isolated venv, and run
as child processes started by `aive/stages/upscale/engine_runner.py`.

| Model (manifest) | Engine | Venv | Code / weights | Licence |
|---|---|---|---|---|
| `relayvsr_x4` | RelayVSR x4 ("RazorNext") | `venv_relayvsr` (py3.12, torch 2.10 cu128, diffusers 0.37.1) | `apps/relayvsr` + `apps/relayvsr/weights` (10.2 GB) | Apache-2.0 |
| `vosr_x2` | VOSR 2.0 ("VisionNext") | `venv_vosr` (py3.12, torch 2.10 cu128, diffusers 0.35.0) | `apps/vosr` + `apps/vosr/preset/ckpts` (~7 GB) | Apache-2.0 |
| `kandinsky_x2`, `kandinsky_x4` | Kandinsky-6-SR 2.0 (video) | `venv_kandinsky` (py3.12, torch 2.10 cu128, diffusers ≥0.42) | `apps/kandinsky/hf` (~17.5 GB) | MIT (weights: Kandinsky 6 licence) |
| `kandinsky_imagesr_x2`, `kandinsky_imagesr_x4` | Kandinsky ImageSR 2.0 Flash (one-step per-frame image SR) | same `venv_kandinsky` (`kandinsky-image-sr` 1.2) | `apps/kandinsky/hf` (+4.3 GB) | MIT (FLUX.1-schnell VAE: Apache-2.0) |
| `sdxl_hires_x2`, `sdxl_hires_x4` | SDXL "HiRes Fix" detail pass: Lanczos xN + tiled SDXL img2img at low denoise (`engine_stream.py --engine sdxl`) | `venv_diffusion` (py3.12, torch 2.10 cu128, diffusers 0.35.2, transformers 4.57.6, accelerate) | `apps/diffusion/sdxl-base` (SDXL base 1.0 fp16, ~7 GB) | CreativeML OpenRAIL++-M (SDXL base 1.0) |
| `ltx25_x2`; widescreen `ltx_outpaint` | LTX-2.5 upscale via WanGP; widescreen generative outpainting with the In-Outpainting IC-LoRA (`ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors`, 1.31 GB in `apps/wangp/loras/ltx2/`) | `venv_ltx` (py3.11, torch 2.10 cu130) | `apps/wangp` (models download on first use) | WanGP / LTX-2 Community licences |
| audio mode `overtone` (`overtone_base`, `overtone_small`) | Overtone (mrfakename/overtone): 48 kHz stereo bandwidth extension / codec restoration, 2 flow-matching steps (`engine_overtone.py`) | `venv_overtone` (py3.12, torch 2.10 cu128, overtone 0.1) | `apps/overtone` (overtone-base 61.6 MB + overtone-small 37.4 MB) | Apache-2.0 |
| audio modes `separate_sr_remix` / `separate_sr_multichannel` | Separator: Demucs 4.1 `htdemucs` (4 stems) **or** DeFormer 1.0 (`deformer_m.pt` default; `deformer_s`, `deformer_paper`, `deformer_paper_adv`) — 12 stems folded into the same 4 groups; + AudioSR 0.0.7 (`audiosr_basic`, `audiosr_speech`) | `venv_audio` (py3.11, torch 2.10 cu128 + torchaudio 2.10, numpy 1.23.5, transformers 4.30.2) | `apps/audio/hf` (2 × 6.2 GB AudioSR) + `apps/audio/deformer` (4 checkpoints, 2.0 GB; sha256-checked) + Demucs `htdemucs` on first run | MIT (AudioSR, Demucs); **DeFormer weights CC-BY-NC 4.0 (non-commercial)** |
| Image-tab `ideogram_enabled` + `ai_edit_model="qwen"` (`GROUP_IDEOGRAM` "AI image edit") | Qwen-Image-Edit-2511 (Qwen/Qwen-Image-Edit-2511, Apache-2.0, public): 20B MMDiT + Qwen2.5-VL-7B text encoder, 40 steps, true CFG 4.0, NF4 transformer via bitsandbytes `PipelineQuantizationConfig` + `enable_model_cpu_offload` (`engine_qwen_edit.py`, diffusers 0.43 `QwenImageEditPlusPipeline`) | `venv_qwen` (py3.12, torch 2.12.1 cu130, diffusers 0.43.0, transformers 5.27.1, accelerate 1.16.0, bitsandbytes) | `apps/qwen/weights` (~58 GB: transformer 40.9 GB BF16 shards, text_encoder 16.6 GB, vae 0.25 GB; `snapshot_download`, public) |
| Image-tab `ideogram_enabled` (`GROUP_IDEOGRAM`, `ai_edit_model="ideogram"`); widescreen `ideogram_outpaint` | Ideogram 4.6 dev AI image edit (ideogram-ai/Ideogram-4.6-dev): 9.3B single-stream flow-matching DiT, Qwen3-VL-8B text encoder, 12 steps, no CFG, snapback (`engine_ideogram.py`); the same helper runs the **Outpaint LoRA** (`ausboss/Ideogram-4.6-Dev-Outpaint-LoRA`, 212 MB in `apps/ideogram/loras/outpaint/`) — `--lora/--lora-strength/--outpaint-mask` | `venv_ideogram` (py3.12, torch 2.12.1 cu130, transformers 5.27, bitsandbytes, peft; `ideogram-4-6` from GitHub @`8d4685d`) | `apps/ideogram/fp8` (ideogram-ai/Ideogram-4.6-dev-fp8, 18.7 GB of weights, 21 GB repo) or `apps/ideogram/nf4` (Ideogram-4.6-dev-nf4, 12 GB) — **gated**: accept the licence on the model page + `hf auth login` | weights: Ideogram 4.6 Non-Commercial (commercial only < US$1M revenue); code Apache-2.0 |

One venv per engine on purpose: RelayVSR pins `diffusers==0.37.1`, VOSR pins
`0.35.0`, Kandinsky needs `>=0.42.0`, and WanGP needs Python 3.11 + torchaudio +
CUDA 13 torch. The audio engine needs Python 3.11 too, because AudioSR 0.0.7
pins `numpy<=1.23.5`, `librosa==0.9.2` and `transformers==4.30.2`, plus
`torchaudio` which cannot load against the app venv's torch 2.12. `uv` hardlinks
the shared torch wheels from `engines/cache/uv`, so the duplicates cost disk
only for the differing packages.

## Setup

```bash
python engines/setup_engines.py                  # all four engines (venv + code + weights)
python engines/setup_engines.py relayvsr vosr    # selected engines
python engines/setup_engines.py --skip-weights   # venv + code only
python engines/setup_engines.py --status         # what is installed
```

It uses the `uv.exe` that builds the launcher (`packaging/build/uv.exe`, or
`AIVE_UV`), installs a uv-managed Python 3.12 / 3.11 under `engines/python/`,
creates the venvs, installs the pinned wheels, downloads the engine code (pinned
GitHub archives) and the weights from Hugging Face. Everything in this folder
except this README, `setup_engines.py` and `helpers/` is gitignored.

From the packaged launcher the app looks for engines in
`%LOCALAPPDATA%/ai-video-enhancer/engines`; install them there from a checkout with

```bash
AIVE_ENGINES_DIR="$LOCALAPPDATA/ai-video-enhancer/engines" python engines/setup_engines.py
```

(`AIVE_ENGINES_DIR` overrides the location in both the app and the installer;
the helper scripts always run from the app's own `engines/helpers/`.)

## How the app drives them

* **Streaming engines** (RelayVSR, VOSR 2.0, Kandinsky-6-SR) — one long-lived
  child process per pass, talking to `helpers/engine_stream.py` over
  stdin/stdout with a tiny framed RGB24 protocol (`[u32 size][payload]`; size 0
  = end of stream, `0xFFFFFFFF` = quit). The model loads once per job and the
  same process handles every scene segment. Select the model in Settings →
  Upscale like any other SR model; if the engine is not installed the job fails
  with the exact setup command.
* **File-based engine** (LTX-2.5, model `ltx25_x2`) — each segment is written to a temporary
  lossless video, upscaled by `helpers/engine_ltx.py` through WanGP's headless API
  (`submit_media_postprocessing(src, spatial_upsampling=..., prompt=...)`) and decoded back.
  **Default method is `ltx25_refine` = the Refine Details IC-LoRA**
  (`ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors`, 1.3 GB, WanGP lora_dir `ltx2`): the
  source is Lanczos-resized and refined in overlapping 1024x576 tiles fused at every denoise
  step, keeping framing / exposure / colour. `--gentle` (default) starts from the source
  latents (3 steps, closest to the source); `--no-gentle` rebuilds detail from noise (8 steps,
  the official ComfyUI Tiled Fusion graph). `--refine-window` (49..121 frames, default 97 =
  the training clips) and `--refine-tiles` (0 = auto from free VRAM) are WanGP extension
  config: the helper patches `wgp.server_config["spatial_upsamplers"]["ltx2"]` after
  `session.ensure_ready()`. The prompt is the task-level `prompt=` override (WanGP's
  `build_media_postprocessing_settings` defaults it to the literal "Media postprocessing" and
  the refiner copies it into `refine_prompt`; empty prompt = WanGP's style-only default
  `DEFAULT_REFINE_PROMPT`). **The other method, `ltx25` (Pixel Spatial Upscaler IC-LoRA), is a
  creative re-render** (guide downscaled x2, ancestral sampling) that invents objects, faces
  and text — that was the "all hallucinations" result; it is kept only as the opt-in
  `ltx_upscale_mode="pixel"` setting. WanGP downloads the LTX-2.5 model files on first use;
  `install_ltx` prefetches the In-Outpainting and Refine Details IC-LoRAs.
* **Widescreen outpainting** (`helpers/engine_outpaint.py`, app mode `ltx_outpaint`) —
  uses the same WanGP install: the clip is the control video and
  `video_guide_outpainting_ratio` expands it to the target aspect with the
  In-Outpainting IC-LoRA (WanGP's "new outpainting" path,
  `LTX2_OUTPAINTING_METHOD = 2`; the default 1 would use the older
  `ic-lora-outpaint`). Long clips run in 49-frame windows in one process.
  Measured at 1280x704 on a 32 GB card: profile 1 ≈ 22.5 GiB peak (~55 s per
  window), profile 4 ≈ 6.7 GiB (streamed from RAM, ~4x slower).
* **SDXL HiRes Fix** (`helpers/engine_stream.py --engine sdxl`, app models
  `sdxl_hires_x2` / `sdxl_hires_x4`) — streaming, one long-lived process per pass:
  each frame is Lanczos-upscaled xN, covered by tiles (`--sdxl-tile` 1024,
  `--sdxl-overlap` 128) that run through `StableDiffusionXLImg2ImgPipeline`
  (fp16) with `--denoise` strength (0.30 default) and feather-blended. The prompt
  is encoded once per process. ~8 GB weights + activations (min_vram 12 GB).
  Install: `python engines/setup_engines.py diffusion` (~7 GB).
* **Audio engine** (Demucs + AudioSR) — `helpers/engine_audio.py` runs once per job
  on the video's audio track (or the external audio file set in Settings):
  Demucs `htdemucs` separates vocals/drums/bass/other, AudioSR super-resolves
  every stem channel to 48 kHz, then the stems are either summed back to stereo
  (`separate_sr_remix`) or written as four channel pairs in 7.1 order
  (`separate_sr_multichannel`). The app encodes the result to AAC (mp4) or FLAC
  (mkv) and stream-copies it into the final video. Select it in Settings → Audio
  enhancement → Mode; AudioSR model (`basic` / `speech` / `none`) and DDIM steps
  are next to it.

## Notes

- **Kandinsky ImageSR 2.0 Flash** runs per frame through the streaming adapter
  (`--engine kandinsky_imagesr`, scale x2/x4, creativity 4). NATTEN (the fast
  neighborhood-attention kernel) has no Windows wheels, so the package falls back
  to its slower PyTorch SDPA neighborhood attention; steady state is still fast
  (about 0.1 s per 64×48 → 256×192 frame on an RTX 5090 once loaded).
- **AudioSR** is run per channel (it is a mono model): 4 stems × 2 channels = 8
  passes per job. Each channel is split into 10.24 s windows (5.12 s hop, linear
  crossfade on assembly — `SR_CHUNK_S`/`SR_HOP_S` in the helper): AudioSR's DiT
  attends over the whole latent sequence, so one 232 s channel in a single call
  reserves ~31 GB VRAM + 80 GB RAM, spills to Windows shared memory and runs for
  over an hour with no output; 10.24 s windows stay at ~27 GB peak and run at
  2.5–4× realtime once warm (≈4.5 s per window, 50 steps), with a
  `PROGRESS … AudioSR <stem> ch c/2 chunk i/n` line per window. The helper swaps
  `torchaudio.load` for soundfile (torchaudio ≥ 2.9 routes through TorchCodec) and
  clamps AudioSR's low-pass cutoff (scipy rejects `Wn == 1.0` on near-empty stems).
- **Ideogram 4.6** (ideogram-ai/Ideogram-4.6-dev, 9.3B single-stream flow-matching DiT):
  AI image edit for Image-tab jobs (`aive/stages/ideogram.py` → `helpers/engine_ideogram.py`,
  runs BEFORE upscale/face: the prompt describes one change, the model keeps the rest; 12
  steps, no CFG, output at the input size on a 32 px grid, snapback restores unedited
  pixels). Weights are **gated** on Hugging Face: accept the licence on the model page,
  run `hf auth login` (or set `HF_TOKEN`), then `python engines/setup_engines.py ideogram`
  (`AIVE_IDEOGRAM_VARIANT=nf4` fetches the 14 GB nf4 repo instead of fp8, 21 GB). The bf16
  repo (38 GB; text encoder 16.3 GB + DiT 18.6 GB) does **not** fit a 32 GB card. The
  app-side check says "not installed" until `apps/ideogram/<variant>/{transformer,
  text_encoder,vae}` exist, and the hint spells out the licence + login step.
  Measured on the RTX 5090 with fp8 (768×512, 12 steps, snapback): **172–194 s per edit
  = ~153 s model load (17 GB fp8 weights: text_encoder 8.2 GB + transformer 8.7 GB) +
  ~19 s generation**, peak VRAM 22.9 GB. The helper is one-shot per job (it exits before
  the next stage, so the image stages never co-reside in VRAM); a second edit in the
  same session costs the same load again. `HF_TOKEN` may come from an uncommitted `.env`
  in the repo root (`_dotenv_token()` in `setup_engines.py`).
  **Outpaint LoRA** (image widescreen mode `ideogram_outpaint`):
  `ausboss/Ideogram-4.6-Dev-Outpaint-LoRA` →
  `apps/ideogram/loras/outpaint/ideogram-4.6-dev-outpaint.safetensors` (212 MB, public,
  fetched by `install_ideogram`). `engine_ideogram.py --lora PATH --lora-strength 0.5
  --outpaint-mask MASK.png --no-snapback` wraps the transformer's qkv/o/w1/w2/w3/adaln
  Linears (`base(x) + strength·(x Aᵀ) Bᵀ`, rank 32 / alpha 32) and runs the mask Snapback
  (threshold 255, blur 0, feather 24 px, shade match) — the LoRA card's ComfyUI recipe
  (gray `#808080` padding, reference canvas, trigger prompt, 12 steps). Measured on the
  RTX 5090 (fp8, 1024x768 photo -> 1368x768, canvas 1376x768 = 1.06 MP, 12 steps,
  strength 0.5): ~152 s weight load + 26.6 s sampling, peak VRAM ~23.5 GB; the 204 wrapped
  layers cost next to nothing. The LoRA A/B buffers are moved onto the base layer's device
  (CPU-resident buffers fail with `Expected all tensors to be on the same device ... mat2 is
  on cpu`). Cold disk cache: the same load took ~5.7 min once.
- **Qwen-Image-Edit-2511** (Qwen/Qwen-Image-Edit-2511, Apache-2.0, public): 20B MMDiT image edit
  with a Qwen2.5-VL-7B text encoder (`aive/stages/qwen_edit.py` -> `helpers/engine_qwen_edit.py`,
  image edit pass before widescreen/upscale/face; selected with `ai_edit_model = "qwen"` in the
  "AI image edit (Ideogram 4.6 / Qwen-Image-Edit 2511)" group). Model-card sampler: 40 steps,
  true_cfg_scale 4.0, guidance_scale 1.0, negative prompt " ". BF16 weights are 57.7 GB
  (`apps/qwen/weights`: transformer 40.9 GB in 5 shards, text_encoder 16.6 GB, vae 0.25 GB), so
  the helper loads the transformer 4-bit NF4 (`PipelineQuantizationConfig(quant_backend=
  "bitsandbytes_4bit", components_to_quantize=["transformer"])`, double quant, bf16 compute) and
  calls `enable_model_cpu_offload()`: the text encoder (16.6 GB) and the quantized transformer
  (~12 GB) take the GPU one at a time. diffusers 0.43 `QwenImageEditPlusPipeline` generates at
  the input aspect ratio at ~1 MP (`calculate_dimensions(1024*1024, aspect)`, multiples of 16) —
  the helper resizes the result back to the input size. Weights: `python engines/setup_engines.py
  qwen` (public, no token; the text encoder is SHARDED — `text_encoder/*.json` +
  `text_encoder/model*.safetensors`; a plain `text_encoder/model.safetensors` pattern matches
  nothing and silently skips 16.6 GB). **`llm_int8_skip_modules = ["transformer_blocks.0.img_mod",
  "proj_out"]` is mandatory**: NF4 on those layers turns every edit into mottled noise (the
  pre-quantized community build `toandev/Qwen-Image-Edit-2511-4bit` uses the same skip list).
  Measured RTX 5090 (NF4, 1024x768 photo -> 1024x768, 40 steps, true_cfg_scale 4.0, seed 0):
  ~28.6 s load (warm disk; ~99 s cold) + 128.5 s sampling (~2.8 s/step, true CFG = 2 transformer
  passes per step + VAE), 166 s whole image job, peak VRAM 18,255 MiB. Output is clean and
  follows the prompt (lake photo -> orange sunset sky, composition kept). Also needs `peft` in
  `engines/venv_qwen` (diffusers' `load_lora_weights()` raises "PEFT backend is required" without it).
  **Multiple Angles LoRA** (fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA, Apache-2.0, 295 MB, rank
  16, `apps/qwen/loras/qwen-image-edit-2511-multiple-angles-lora.safetensors`, diffusers/PEFT keys
  `transformer.transformer_blocks…`): camera-view control, selected with
  `ai_edit_model = "qwen_angles"` in the same group. Its prompt format is fixed —
  `<sks> <azimuth> <elevation> <distance>` (8 azimuths x 4 elevations x 3 distances = 96 poses; the
  card: "use the exact prompt format, <sks> is essential") — so the UI composes it from the
  Azimuth / Elevation / Distance combos and shows the exact string; LoRA strength 0.8-1.0 (default
  0.9). Helper flags `--lora <file> --lora-strength <f>` -> after the pipeline is built (before
  offload) `pipe.load_lora_weights(path, adapter_name="adapter")` +
  `pipe.set_adapters(["adapter"], adapter_weights=[f])` (PEFT LoRA on the 4-bit transformer; exit
  code 3 on failure). install_qwen downloads the LoRA with `hf_hub_download`.
  Measured (RTX 5090, img32 3D render 1024x768, `<sks> right side view high-angle shot medium
  shot`, 40 steps, strength 0.9, seed 0): LoRA attach 0.9 s, sampling 122 s (~3.05 s/step),
  helper 274 s (load 124.6 s), whole image job 284 s, peak VRAM 18,255 MiB, same greedy result on
  a repeat run (mean |diff| 39.13, 85.7% pixels changed). The first LoRA load on a fresh
  download can take minutes (disk scan); warm runs are instant. Note: `peft` must be in
  `engines/venv_qwen` (diffusers raises "PEFT backend is required for load_lora_weights()").
- **DeFormer** (facebook/DeFormer, `deformer` 1.0.0 from GitHub @ `4799017`) is an
  alternative separator for the same audio modes: 12 instrument stems
  (drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys,
  sitar, sfx, strings) in one pass, 4 s windows at 44.1 kHz with overlap-add.
  The helper patches `DeFormer._decode` (slot-wise decoder, `make_slotwise_decode`):
  upstream folds all 12 slot rows into the decoder batch (and repeats the encoder
  skips 12×), the fusion tensors reach ~2.6 GB fp32 and the forward reserves
  25–30 GB — on a 32 GB card that spills to Windows shared memory and one 4 s
  window takes ~80 s (a 3-hour job for a 232 s track). Decoding one slot row at a
  time is bit-identical (max |diff| = 0) and takes 1.0 s (paper/paper_adv), 1.5 s
  (S) or 2.6 s (M) per window with 6.6–14 GB peak.
  It is installed with `--no-deps` into `venv_audio` because it declares
  `numpy>=1.24` while AudioSR pins `numpy<=1.23.5` (its code only needs torch,
  torchaudio and soundfile). Stems fold into vocals / drums / bass / other for the
  remix and multichannel outputs; all 12 individual stems are written to
  `stems/deformer/<name>.wav` under the job store. The weights are **CC-BY-NC 4.0
  (non-commercial)** — check that before using the output commercially.
- **Overtone** (mrfakename/overtone, Apache-2.0, experimental) restores compressed or
  band-limited stereo audio to 48 kHz in 2 flow-matching steps (no vocoder). It declares
  `numpy>=1.24` while AudioSR pins `numpy<=1.23.5`, so it gets its own venv
  (`venv_overtone`, Python 3.12) instead of `venv_audio`; the helper reads the checkpoint
  pair from `apps/overtone` with `Overtone.from_local`, decodes via FFmpeg to 48 kHz float32
  stereo and writes a 48 kHz WAV (the app encodes AAC/FLAC). `audio_overtone_variant`
  (base|small) and `audio_overtone_steps` (1/2/4/8) tune it; install with
  `python engines/setup_engines.py overtone` (~100 MB weights, no gated repo).
- Hugging Face downloads use plain HTTPS (`HF_HUB_DISABLE_XET=1` in the installer):
  the xet backend stalled on the 6 GB AudioSR checkpoint.

## Files

```
setup_engines.py        installer (stdlib only; run with any Python 3)
helpers/engine_stream.py  streaming adapter for RelayVSR / VOSR / Kandinsky (VSR + ImageSR)
helpers/engine_ltx.py     LTX-2.5 adapter through WanGP
helpers/engine_outpaint.py LTX-2.5 + In-Outpainting IC-LoRA spatial outpainting (widescreen, video)
helpers/engine_ideogram.py Ideogram 4.6 image edit + Outpaint LoRA (image widescreen, --lora/--outpaint-mask)
helpers/engine_qwen_edit.py Qwen-Image-Edit-2511 image edit (diffusers QwenImageEditPlusPipeline, NF4 transformer)
helpers/engine_audio.py   Demucs + AudioSR audio pipeline
venv_<engine>/          per-engine Python venvs (gitignored)
apps/<engine>/          engine code + weights (gitignored)
python/  cache/uv/      uv-managed interpreters and download cache (gitignored)
```
