# Technical Specifications — AI Video Enhancer (v2 Capabilities)

> **Status:** Code-complete & verified · November 2026; corrected & extended Dec 2026 (FILM TorchScript, face restoration, inference backends, widescreen/stereo facts)
> **Companions:** [design-v2.md](design-v2.md) · [plan-v2.md](plan-v2.md) · [plan.md](plan.md)

---

## Spec 1: Best Modern Open-Source Upscale Models (Transformer & Diffusion)

### 1.1 Hybrid Attention Transformer (HAT) & Real-HAT
- **Architecture**:
  - Reference: "Activating More Pixels in Image Super-Resolution with Hybrid Attention Transformer", Chen et al., CVPR 2023 (XPixelGroup).
  - Integrates Channel Attention (capturing global statistics across features) with Window-based Self-Attention (aggregating local spatial details and cross-window interactions).
  - Outperforms pure CNNs (Real-ESRGAN) and pure Swin Transformers (SwinIR) in PSNR, SSIM, and perceptual detail reconstruction on anime and film.
- **Model Variants**:
  - `hat_x4`: 4× Hybrid Attention Transformer for deep texture and edge reconstruction (the only HAT checkpoint in the manifest; there is no `real_hat_gan_x4`).
- **Implementation**:
  - Pure PyTorch module in `aive/stages/upscale/_hat_arch.py`.
  - Registered in `aive/stages/upscale/sr_model.py` (`name="hat_x4"`, `scale=4`, `pad_mod=16`, `min_dim=32`).
- **License**: Apache-2.0 / MIT (XPixelGroup).

### 1.2 SwinIR-Large (Image Restoration Using Swin Transformer)
- **Architecture**:
  - Reference: "SwinIR: Image Restoration Using Swin Transformer", Liang et al., ICCV 2021 Workshops.
  - Uses Residual Swin Transformer Blocks (RSTB) with shifted window multi-head self-attention.
  - Highly robust against ringing artifacts, grain degradation, and edge overshoot.
- **Implementation**:
  - Pure PyTorch module in `aive/stages/upscale/_swinir_arch.py`.
  - Registered in `aive/stages/upscale/sr_model.py` (`name="swinir_x4"`, `scale=4`, `pad_mod=8`, `min_dim=16`).
- **License**: Apache-2.0 (JingyunLiang/SwinIR).

### 1.3 SeedVR2-3B Video Diffusion Super-Resolution
- **Architecture**:
  - ByteDance NaDiT 3B Diffusion Transformer with Video-VAE-v3.
  - Temporal clip-level processing ensuring flicker-free multi-frame consistency.
  - Wavelet color-fix maintaining ground-truth color distribution.
- **Implementation**:
  - Runner in `aive/stages/upscale/_seedvr/runner.py`.
- **License**: Apache-2.0.

### 1.4 NERVE x2 / x4 (Phips/NERVE — "OptiPulsar" in FFmpeg Forge)
- **Architecture**: norm-free Conv-ReLU-Conv residual stack — 5x5 stem (64 ch), 24 residual blocks, PixelShuffle head plus a bicubic base residual. ~0.7M params at x2, ~1.8M at x4. No normalization, no attention.
- **Implementation**: `aive/stages/upscale/_nerve_arch.py`; registered as `nerve_x2` (scale 2, `max_scale=2`) and `nerve_x4` (scale 4). Weights are `.safetensors` (7.1 MB each, `Phips/NERVE` `models/2x_NERVE_release.safetensors` / `4x_NERVE_release.safetensors`, sha256 pinned in the manifest); `load_sr_state_dict` reads safetensors directly.
- **License**: Apache-2.0 (Phips/NERVE).

### 1.5 DAT x4 family (Dual Aggregation Transformer, ICCV 2023)
- **Architecture**: inter-block and intra-block window attention with dual spatial/channel aggregation (Chen et al., ICCV 2023). Variants registered: `dat_x4` (split 8x32, embed 180, 6x6 blocks, expansion 4), `dat_2_x4` (expansion 2), `dat_s_x4` (split 8x16, expansion 2), `dat_light_x4` (60 ch, 18 blocks, 3conv residual, pixelshuffledirect).
- **Implementation**: `aive/stages/upscale/_dat_arch.py` (vendored from zhengchen1999/DAT, basicsr registry removed, timm >= 1.0 imports). Checkpoints are `{"params": state_dict}` from the official Google Drive folder (154.7 / 140.3 / 88.3 / 45.8 MB).
- **Precision**: `dat_x4` and `dat_2_x4` **overflow to NaN in fp16** on real weights (measured) — their specs set `fp32=True`, so the runner loads fp32 weights and builds a default-precision (fp32) TRT engine. `dat_s_x4` / `dat_light_x4` are fp16-safe. Window attention requires input dims divisible by the split size (pad_mod 32 / 32 / 16 / 32).
- **License**: Apache-2.0 (zhengchen1999/DAT).

### 1.6 RealBasicVSR x4 (CVPR 2022, real-world video SR)
- **Architecture**: iterative image-cleaning module (up to 3 residual passes until the residue drops below 5/255 — the upstream test setting) followed by BasicVSR bidirectional propagation with SPyNet optical flow and x4 PixelShuffle upsampling (64 ch, 20 propagation + 20 cleaning blocks).
- **Implementation**: `aive/stages/upscale/_realbasicvsr_arch.py`, reusing the MMEditing-lineage helpers already vendored for BasicVSR++ (`_basicvsr_pp_arch`: flow_warp, PixelShufflePack, ResidualBlocksWithInputConv, SPyNet). Runs as a sliding-window clip model (`_VIDEO_RESTORE_WINDOWS["realbasicvsr_x4"] = (16, 4)`), fp32. Checkpoint: `realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth` (148.2 MB); the loader prefers the `generator_ema.` weights, matching the official `is_use_ema=True` inference.
- **License**: Apache-2.0 (OpenMMLab MMEditing).

### 1.7 External diffusion engines (own venvs under `engines/`)

These engines pin their own torch/diffusers generation and Python version, so they
cannot run in the app venv. `engines/setup_engines.py` gives each one its own venv,
code folder and weights (all gitignored), and the app runs it as a child process
(`aive/stages/upscale/engine_runner.py`):

| Manifest model | Engine | Venv | Native scale | Weights |
|---|---|---|---|---|
| `relayvsr_x4` | RelayVSR (kopperx/RelayVSR, Apache-2.0) — "RazorNext" | `engines/venv_relayvsr` (py3.12, torch 2.10 cu128, diffusers 0.37.1) | x4 | 10.2 GB (`wan.safetensors` + `flash.safetensors`) |
| `vosr_x2` | VOSR 2.0 (cswry/VOSR, Apache-2.0) — "VisionNext" | `engines/venv_vosr` (py3.12, torch 2.10 cu128, diffusers 0.35.0) | x2 | ~7 GB (VOSR2 EMA + Qwen-Image VAE + DINOv2-L) |
| `kandinsky_x2`, `kandinsky_x4` | Kandinsky-6-SR 2.0 (Kandinsky Lab, MIT) | `engines/venv_kandinsky` (py3.12, torch 2.10 cu128, diffusers >= 0.42) | x2 / x4 | ~17.5 GB (diffusers bundle) |
| `kandinsky_imagesr_x2`, `kandinsky_imagesr_x4` | Kandinsky ImageSR 2.0 Flash (Kandinsky Lab, MIT) — one-step prompt-free image SR, applied per frame | same `engines/venv_kandinsky` (`kandinsky-image-sr` 1.2) | x2 / x4 | 4.26 GB (2B transformer + FLUX VAE) |
| `ltx25_x2` | LTX-2.5 Refine Details IC-LoRA upscale via WanGP (WanGP / LTX-2 Community licences) | `engines/venv_ltx` (py3.11, torch 2.10 cu130, torchaudio) | x2 | models downloaded by WanGP on first use; IC-LoRA via `setup_engines.py ltx` |
| `sdxl_hires_x2`, `sdxl_hires_x4` | SDXL "HiRes Fix" detail pass (CreativeML OpenRAIL++-M) — Lanczos xN then tiled SDXL img2img at low denoise (Ultimate SD Upscale style), streaming per frame | `engines/venv_diffusion` (py3.12, torch 2.10 cu128, diffusers 0.35.2, transformers 4.57.6, accelerate) | x2 / x4 | 7 GB SDXL base 1.0 fp16 in `engines/apps/diffusion/sdxl-base` (`setup_engines.py diffusion`) |

- **SDXL HiRes Fix** (`sdxl_hires_x2/x4`, `engine_stream.py --engine sdxl`): a detail /
  texture pass for a pre-upscaled image, run per frame over the same framed protocol.
  Each frame is upscaled xN with PIL LANCZOS and covered by tiles (`--sdxl-tile`, default
  1024 px; `--sdxl-overlap` 128 px) that go through `StableDiffusionXLImg2ImgPipeline`
  (SDXL base 1.0 fp16) with `strength = denoise` (default 0.30, effective steps =
  `steps * denoise`) and are feather-blended back together. The prompt/negative prompt
  are encoded once per process; the seed is fixed (seed + tile index) to limit flicker.
  `sdxl_hires_enabled` + `sdxl_hires_scale` (1..4) make `upscale_config()` append the SDXL
  pass (`sdxl_hires_x2` for 1–2, `sdxl_hires_x4` for 3–4) after the upscale passes — or
  run it alone when `sr_enabled` is off; with the checkbox off the pass list is unchanged.
  Settings `sdxl_prompt`, `sdxl_negative`, `sdxl_denoise`, `sdxl_steps`, `sdxl_cfg`,
  `sdxl_tile`, `sdxl_overlap`, `sdxl_seed` flow Settings → PipelineConfig →
  UpscaleConfig → `EngineStreamRunner(extra_args=...)` and are part of the content
  fingerprint. The SDXL pass accepts scale 1..4: `--u` is its Lanczos factor and the
  helper runs at the requested scale (`_run_engine_pass` disables the post resize for
  `sdxl`), so **1× = detail pass at the same resolution** — the intended use after a
  real upscaler (SeedVR2 x4 / RelayVSR x4); the scale combos enable 1× only for the SDXL
  models. It adds crisp texture, it does not invent structure. SD 3.5 Medium/Large are
  gated on Hugging Face (licence acceptance + token) and are not downloaded automatically.
- **Streaming engines** (RelayVSR, VOSR 2.0, Kandinsky-6-SR): one long-lived child
  process per pass speaks the framed RGB24 protocol of
  `engines/helpers/engine_stream.py` (`[u32 size][payload]` on stdin/stdout; size 0
  = end of stream, `0xFFFFFFFF` = quit). The process is kept across scene segments,
  so the model loads once per job. RelayVSR uses Triton (`triton-windows`) when it
  imports, else an exact PyTorch SDPA fallback for its Wan spatial attention and
  Flash local attention. VOSR runs fp32 with tiled latent inference (tile 512).
  Kandinsky runs clips of 121 frames (1 + 8k alignment) with an 8-frame cross-fade.
- **File-based engine** (LTX-2.5): a segment is written to a temporary lossless
  video, upscaled through WanGP's headless API
  (`submit_media_postprocessing(src, spatial_upsampling="ltx25_refine*2", prompt=...)`) and
  decoded back; the frame count is resampled to the segment's expected count. The default
  **Refine Details IC-LoRA** method (`ltx_upscale_mode="refine"`) keeps the source; the
  Pixel Spatial Upscaler (`"pixel"`) is a creative re-render that hallucinates. Activation:
  `ltx_enabled` (UI checkbox "Enable LTX-2.5 video upscale pass", `ltx_scale` 1|2) appends an
  `SRPassConfig(model="ltx25_x2", scale=ltx_scale)` pass after the SR passes (alone when SR is
  off, before the SDXL pass; skipped when `ltx25_x2` is already a pass); selecting `ltx25_x2` as
  the Pass 1/2 model is equivalent and the LTX options apply to that pass either way.
  Settings `ltx_upscale_mode`, `ltx_refine_prompt`, `ltx_refine_gentle`, `ltx_refine_window`,
  `ltx_refine_tiles` (Settings → PipelineConfig → UpscaleConfig, content fields);
  `EngineFileRunner(..., mode=, prompt=, gentle=, refine_window=, refine_tiles=)` builds the
  helper command; the helper patches `wgp.server_config["spatial_upsamplers"]["ltx2"]` for the
  refiner knobs and passes the style prompt as the task-level `prompt`.
- **Engine models are not downloaded by the model chooser**; `download_model`
  raises with the exact `setup_engines.py <engine>` command when an engine is
  missing, and the model chooser dialog hides them.
- **Registry**: `kind: "engine"` (streaming) / `"engine_file"` (LTX) in the
  manifest; native scale from `engine_runner.ENGINE_SPECS`. A requested scale
  different from the native one is reached with one LANCZOS resize.
- **Kandinsky ImageSR 2.0 Flash** (`kandinsky_imagesr_x2/x4`, `engine` =
  `kandinsky_imagesr`, sharing `venv_kandinsky`): per-frame `pipe(image,
  upscale_factor=scale, creativity=4)` from `kandinsky_image_sr` (bf16, one-step,
  prompt-free; `enable_acceleration()` when the bundle supports it). `ENGINE_VENV`
  maps the engine id to the shared venv.
- **Audio engine** (`engines/venv_audio`, Python 3.11, torch/torchaudio 2.10 cu128,
  demucs 4.1, audiosr 0.0.7 + numpy 1.23.5 / librosa 0.9.2 / transformers 4.30.2):
  audio modes `separate_sr_remix` and `separate_sr_multichannel` call
  `engines/helpers/engine_audio.py`: stem separation — Demucs `htdemucs` (vocals,
  drums, bass, other) or **DeFormer** (`facebook/DeFormer` 1.0.0, 12 stems folded
  into the same 4 groups; `deformer_m.pt` default, also `deformer_s`,
  `deformer_paper`, `deformer_paper_adv`; weights CC-BY-NC 4.0; all 12 stems kept
  under `stems/deformer/`) → AudioSR (`basic` | `speech` | `none`, DDIM steps, one run per channel,
  output trimmed to the stem length at 48 kHz) → remix (stems summed, stereo) or
  multichannel (stems as channel pairs, 8-channel 7.1: FL/FR vocals, FC/LFE drums,
  BL/BR bass, SL/SR other). The app encodes AAC 256k/512k (`.m4a`, mp4) or FLAC
  (mkv) and stream-copies it into the final video; stems are kept under the job
  store (`audio_enhanced_engine/stems/`). Settings: `audio_sr_model`,
  `audio_sr_steps`, `audio_separator` (`demucs` | `deformer_m` | `deformer_s` |
  `deformer_paper` | `deformer_paper_adv`); manifest `audio` models `audiosr_basic`,
  `audiosr_speech`, `demucs_htdemucs`, `deformer_m`, `deformer_s`,
  `deformer_paper`, `deformer_paper_adv` (kind `engine`). The helper swaps `torchaudio.load` for a
  soundfile reader (torchaudio ≥ 2.9 routes through TorchCodec) and keeps
  `torch.load` at `weights_only=True` with a pickle-error fallback for the
  official HF checkpoint.

---

## Spec 2: Best Modern Open-Source Frame Interpolation Models (Transformer & Diffusion)

### 2.1 EMA-VFI (Extracting Motion and Appearance for Video Frame Interpolation)
- **Architecture**:
  - Reference: "Extracting Motion and Appearance for Video Frame Interpolation", Gao et al., CVPR 2023 (Peking University).
  - Uses an Inter-frame Transformer with Cross-Attention: decouples motion estimation and appearance synthesis into distinct transformer pathways.
  - Excels at large motion displacements, complex occlusions, and non-linear trajectories where CNN flow models (RIFE) produce ghosting or distortion.
- **Implementation**:
  - `aive/stages/interpolate/ema_vfi_model.py` (`EMAVFINet` and `EMAVFIRunner`).
  - Registered in `aive/stages/interpolate/stage.py` (`build_fi_runner`).
  - Contract: `runner(img0, img1, t) -> HWC uint8`.
- **License**: MIT (GaoShilong/EMA-VFI).

### 2.2 FILM (Frame Interpolation for Large Motion)
- **Architecture**:
  - Reference: "FILM: Frame Interpolation for Large Motion", Reda et al., ECCV 2022 (Google Research).
  - Multi-scale cascaded feature pyramid extractor with shared weights across scales, bi-directional feature warping, and scale-agnostic fusion.
  - SOTA handling of extreme displacements, rapid camera movements, and dramatic disocclusions.
- **Implementation**:
  - `aive/stages/interpolate/film_model.py` (`FILMRunner`) running the **official FILM checkpoint exported to TorchScript** (`film_net_fp16.pt` / `film_net_fp32.pt`, jkawamoto / dajes export of the Google Research weights). No home-grown network: the runner calls the TorchScript `forward(x0, x1, batch_dt)` and raises on a missing/foreign checkpoint (never random weights).
  - Contract: RGB float `[0, 1]` inputs, 64-px pyramid alignment (edge-pad + crop), `batch_dt` `(1, 1)`, RGB `[0, 1]` output; the runner converts the pipeline's BGR frames at the boundary and returns `runner(img0, img1, t) -> HWC uint8`.
  - **VRAM (RTX 5090, measured, fp16):** 1080p 2.9 GiB / ~3.6 s per pair · 1440p 5.1 GiB · 4K 11.3 GiB (~1.46 KB per padded pixel). fp32 is 2x the memory and ~20x slower at 4K (22.6 GiB), so the GPU path always runs fp16.
  - **Bounded VRAM:** if the estimated full-frame peak would exceed 65% of currently free VRAM (busy GPU, ≥4K with headroom), the runner switches to spatial tiling — 64-px-aligned tiles, 64-px context overlap, feathered partition-of-unity blend (1080p tiled: 0.62 GiB peak, mean |tiled − full| 0.13/255). A CUDA OOM at full frame also falls back to tiling.
  - Registered in `aive/stages/interpolate/stage.py` (`build_fi_runner`).
- **License**: Apache-2.0 (Google Research).

### 2.3 AMT-S & AMT-L (All-Pairs Multi-Field Transforms)
- **Architecture**:
  - CVPR 2023 correlation volume transformer + multi-flow bidirectional splatting.
  - Runner in `aive/stages/interpolate/amt_model.py`.

---

## Spec 3: Widescreen Video Expansion for Non-Widescreen Sources

### 3.1 Overview & Objective
Convert non-widescreen content (typically 4:3 with aspect ratio ~1.333, or 1:1, or 9:16 vertical) into standard 16:9 widescreen (~1.777) or 21:9 ultrawide (~2.333) without uniform stretching (which distorts characters) and without destructive center cropping (which loses 33% of the image).

### 3.2 Implemented Widescreen Modes (`aive/stages/widescreen/stage.py`)
1. **Mode A: Smart Non-Linear Anamorphic Scaling ("Superview")** — `anamorphic_smart_expand`:
   - The horizontal scale profile $p(u)$ (source px per target px, $u \in [-1, 1]$ the centred target coordinate) is a 1:1 plateau $p = 1$ for $|u| \le c$, then a smoothstep ramp down to an edge value $p_{edge}$ chosen so the whole source width maps exactly onto the whole target width: $q = (w-1)/(W-1) = (1+c)/2 + (1-c)p_{edge}/2$.
   - **The 1:1 plateau is capped by geometry**: all the stretch has to come from the margins, so with an edge-stretch cap of 4x ($p_{edge} \ge 0.25$) the largest feasible plateau is $c_{max} = (2q - 1 - 0.25)/0.75$. For 4:3 → 16:9 ($q \approx 0.747$) that is **~33% of the width at an exact 1:1 scale** (verified: a centred circle stays round, aspect 1.000; the earlier normalised-identity mapping stretched it by the 1.34x frame ratio). A requested `center_safe_ratio` above $c_{max}$ is clamped (and logged); ratios too wide for any 1:1 centre (target > ~1.6x wider than source) fall back to uniform horizontal scaling.
   - 100% of the vertical and horizontal source content is kept (no black bars, no cropping).
2. **Mode B: Dynamic Smart Ambient Outfill** — `ambient_fill_expand`:
   - Original centred at true aspect ratio; wings filled with a stretched, Gaussian-blurred, dimmed copy of the frame plus subtle border drop-shadows.
3. **Mode C: Mirror Outfill (persisted as `generative_outpaint`)** — `mirror_outfill_frame`:
   - Lateral wings are the horizontally mirrored adjacent margins of the frame (resized when the wing is wider than the source), cross-faded 16 px into the frame at the seam.
   - This is a **reflection, not a generative model**, and there is **no optical-flow temporal propagation** (earlier revisions of this spec claimed both; the implementation never had them).
4. **Mode D: Generative Outpaint (`ltx_outpaint`)** — `outpaint.py` + `engines/helpers/engine_outpaint.py`:
   - Whole-clip expansion with **LTX-2.5 22B distilled int8 + the In-Outpainting IC-LoRA** (`ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors`, 1.31 GB, in `engines/apps/wangp/loras/ltx2/`) through the existing WanGP install (`engines/venv_ltx`, `python engines/setup_engines.py ltx`). WanGP's "new outpainting" path (`LTX2_OUTPAINTING_METHOD = 2`, mask built from the expansion dims) is selected by the helper; the source clip is the control video (`video_prompt_type="V"`) and `video_guide_outpainting_ratio` is the target aspect (`"<aspect>:1"`).
   - The clip is written to a temporary lossless video (24 fps), processed in windows of 49 frames (2 s; LTX frame counts are 8k+1, minimum 17 — short windows are padded by cloning the last frame and trimmed back before concatenation) in one WanGP process (the 22B model loads once), then decoded, resampled to the input frame count and downscaled to the stage's target dimensions (the stage contract stays: output = `output_dims(ctx)`).
   - Generation canvas: `widescreen_outpaint_resolution` = `auto` (≈1 MP preset per aspect: 16:9 1280x704, 21:9 1536x640, 4:3 1280x960, 1:1 1024x1024, 9:16 704x1280 — all multiples of 64) or an explicit preset. Optional `widescreen_outpaint_prompt` (empty → neutral continuation prompt; WanGP requires a non-empty prompt) and `widescreen_outpaint_seed` (42). All three are PipelineConfig fields and part of the content fingerprint.
   - **Measured on the RTX 5090 (32 GB), 1280x704, 8 steps, 25/49-frame clips**: WanGP profile 1 (model resident) peaks at **22.5–23.2 GiB VRAM** (~55 s per window); profile 4 (blocks streamed from CPU RAM) peaks at **6.7 GiB** (~4x slower). Without the LTX engine installed the mode raises a `setup_engines.py ltx` hint instead
5. **Mode E: Generative Outpaint for images (`ideogram_outpaint`)** — `ideogram_outpaint.py` + `aive/stages/ideogram.py` + `engines/helpers/engine_ideogram.py`:
   - Single-image expansion (Image tab) with **Ideogram 4.6 Dev + `ausboss/Ideogram-4.6-Dev-Outpaint-LoRA`** (`ideogram-4.6-dev-outpaint.safetensors`, rank 32 / alpha 32, 212 MB, `apps/ideogram/loras/outpaint/`, fetched by `install_ideogram`; public, same Ideogram Non-Commercial licence as the base model). It is the recipe of the LoRA card's ComfyUI workflow (`ideogram-4.6-dev-rotate-outpaint.json`): pad the picture with flat gray `#808080` (the reference image / canvas = output size), prompt = the trigger instruction "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged." + optional `widescreen_outpaint_prompt` sentence, 12 steps (`V4_6_TURBO_12`: mu 1.25, std 2.25, alpha 0.25), **LoRA strength `widescreen_outpaint_strength` = 0.5** (1.0 also works; 0 = plain Ideogram 4.6), Snapback with the paint mask (change threshold 255, blur 0, feather 24 px, shade match).
   - **Canvas plan** (`plan_canvas`, pure): target dims from `compute_target_dimensions`; scale `s = min(1, sqrt(max_mp·1e6 / (target_w·target_h)))` with `max_mp = 1.4` (the trained 0.9–1.5 MP range; the card's workflow pads to 1.4 MP) and at least 256 px per side, canvas sides snapped to the 32 px grid; the source spans the full canvas height, centred. `finish_outpaint` resizes the canvas result to the target size and pastes the original at full resolution, blending 24 px inside the source's left/right edge.
   - **LoRA loading (helper)**: `--lora PATH` (repeatable) / `--lora-strength`; `apply_lora_weights` wraps each targeted Linear (`layers.N.{attention.qkv, attention.o, feed_forward.w1|w2|w3, adaln_modulation}` — keys are `diffusion_model.<path>.lora_A/B.weight`, shapes checked against `in_features`/`out_features`) with `base(x) + strength·(alpha/rank)·(x Aᵀ) Bᵀ` (alpha defaults to the rank; tensors kept float32, cast to the input dtype per call); works over nn.Linear and Fp8Linear alike. `--outpaint-mask PNG` runs `ideogram4.snapback.diff_snapback(out, reference=canvas, mask=mask, change_thr=255, blur=0, feather=24, shade_match=True)`.
   - **Image-only**: `WidescreenStage._ideogram_outpaint` yields one frame; a stream with a second frame raises a clear ValueError (video jobs use `ltx_outpaint`). `outpaint_variant` follows `ideogram_variant`. Missing engine or LoRA → `ideogram_hint()` / `ideogram_outpaint_hint()` (`setup_engines.py ideogram`).
   - **Measured on the RTX 5090** (fp8, 1024×768 photo → 1368×768, canvas 1376×768 = 1.06 MP, 12 steps, strength 0.5, default prompt): ~152 s weight load + ~26.6 s sampling (26.6 s = 12 single passes with the LoRA on 204 Linear layers), whole image job 215.8 s, peak VRAM ≈ 23.5 GB (one-shot helper: no VRAM co-residency with the image stages); source region mean |diff| 0.054/255, wings near-#808080 0.03 %, seam invisible at 1:1. A cold disk cache made the weight load take ~5.7 min instead of ~152 s. of silently falling back.

### 3.3 Optimized End-to-End Flow (temporal stability)

`PipelineConfig.optimized_flow` (Settings group *Temporal stability*) layers a
temporal-stability chain over the existing independent stages — the manual stages
and toggles stay unchanged:

- **Stage order**: `effective_stage_order()` returns `sr_first` while the flow is on
  (interpolation runs after the upscale).
- **Pre-clean**: `effective_preclean_filter()` → `hqdn3d=<ls>:<cs>:<lt>:<ct>` with
  `ls = cs = 1.5·s`, `lt = ct = 6·s` (`preclean_strength` s, clamped 0.25..4), applied
  as a `-vf` chain in `decode_frames(..., vf=...)` (composed with the frame-select
  filter via `decode_filter()`).
- **Lanczos anchor blend**: `effective_lanczos_blend()` (0.20 in the flow, else
  `sr_lanczos_blend`, clamped 0..0.45) → `UpscaleConfig.lanczos_blend`; the upscale
  stage blends every frame-model output and SeedVR2 clip output with
  `cv2.resize(src, out, LANCZOS4)` (`_blend_lanczos`).
- **Deflicker + film grain**: `effective_post_filters()` → `deflicker=mode=am:size=N`
  and `noise=alls=<10·grain_strength>:allf=t+u`, appended as `vf_extra` to the final
  `concat_encode` (after the HDR chain when HDR is on). Encode-only: excluded from
  `content_fingerprint`; preclean and the anchor blend are included.
- **Face restoration**: `PipelineConfig.face_config()` sets `FaceConfig.temporal_flow`
  when `face_temporal_flow` or `optimized_flow` is on (face enabled). The stage tracks
  each face by bbox IoU (≥ 0.20) across frames: temporal pre-clean of the aligned crop
  (motion-adaptive weight from the mean abs crop difference), restore, anchor blend
  with the un-restored crop (`face_anchor_blend`, ≤ 0.40) and temporal smooth of the
  restored crop (`face_temporal_smooth`, ≤ 0.85); state resets per segment and when a
  frame has no faces. Settings `face_temporal_flow`, `face_temporal_smooth`,
  `face_anchor_blend`, `face_preclean` are PipelineConfig fields (content fingerprint).
- **Preset** `optimized` (*Optimized end-to-end*): `optimized_flow=True`,
  `stage_order=sr_first`, SeedVR2 x2 single pass (`sr_passes=[]`), RIFE 4.25 → 60 fps,
  QA auto without AI repairs, H.265 10-bit anime CRF 17, preclean 1.0, anchor 0.20,
  deflicker 10, grain 1.5, `face_temporal_flow=True` (smooth 0.35, anchor 0.15,
  preclean 1.0; does not turn face restoration on by itself). Each piece is also
  available alone (`preclean_enabled`, `deflicker_enabled`, `grain_enabled`,
  `sr_lanczos_blend`, `face_temporal_flow`) with the flow off.

### 3.4 Media types, audio-only and image pipelines

`aive.stages.ingest.media_kind(path)` classifies by extension (`VIDEO_EXTS`,
`AUDIO_EXTS`, `IMAGE_EXTS`). `run_pipeline()` dispatches: audio files →
`aive.core.audio_pipeline.run_audio_pipeline`, images → `aive.core.image_pipeline.
run_image_pipeline`, everything else → the video pipeline (unchanged).

- **Audio-only** (`audio_pipeline.py`): `probe_audio_info()` (codec, sample rate,
  channels, bitrate, duration); the job's temp work folder is **next to the source**
  (`audio_work_dir()` → `<src_dir>/<stem>_aive_tmp/`, so the enhanced intermediate is
  generated in the same folder as the original; falls back to `workspaces/<job>`
  when the source folder is not writable); optional `enhance_audio(out_base=work/"audio_enhanced", container="mkv")`
  (existing FFmpeg / AudioSR / Demucs-DeFormer chain, FLAC 48 kHz intermediate);
  `encode_audio(src, out, fmt)` → m4a (AAC 256k) | flac | wav (pcm_s24le) | mp3
  (320k) | opus (192k). Events: `audio` stage → `encode` stage. Settings
  `audio_output_format`.
- **Image** (`image_pipeline.py`): `decode_image()` (PIL, EXIF transpose, RGB);
  optional **AI image edit** first (`ideogram_enabled` = the enable switch, `ai_edit_model`
  = engine selector `"ideogram"` (default) | `"qwen"` | `"qwen_angles"`, `ideogram_prompt`
  required, shared `ideogram_steps` (Ideogram 12 / Qwen 40) and `ideogram_seed`):
  - `ai_edit_model="ideogram"` — **Ideogram 4.6 AI edit**: `ideogram_variant` fp8|nf4,
    `ideogram_snapback`; `aive.stages.ideogram.ideogram_edit()` runs
    `engines/helpers/engine_ideogram.py` in `engines/venv_ideogram` (ideogram4 9.3B DiT, 12 steps,
    no CFG, output at the input size on a 32 px grid, snapback restores unedited pixels; frame
    must be ≥256 px per side; prompt required; cancel kills the helper); weights
    `apps/ideogram/<variant>` are **gated** on Hugging Face (`hf auth login` + licence
    acceptance; `ideogram_hint()` says so). Events `stage="ideogram"`.
  - `ai_edit_model="qwen"` — **Qwen-Image-Edit-2511** (`Qwen/Qwen-Image-Edit-2511`, Apache-2.0,
    public): `aive.stages.qwen_edit.qwen_edit()` runs `engines/helpers/engine_qwen_edit.py` in
    `engines/venv_qwen` (diffusers 0.43 `QwenImageEditPlusPipeline`, 20B MMDiT + Qwen2.5-VL-7B
    text encoder, 40 steps, `true_cfg_scale` = `qwen_edit_guidance` 4.0, `guidance_scale` 1.0,
    negative prompt " "; the 58 GB BF16 weights `apps/qwen/weights` are loaded with the
    transformer quantized to 4-bit NF4 (`PipelineQuantizationConfig(quant_backend=
    "bitsandbytes_4bit")`) and `enable_model_cpu_offload()` puts one component on the GPU at a
    time; the pipeline generates at the input aspect at ~1 MP, the helper resizes back to the
    input size; cancel/timeout kill the helper tree). Events `stage="qwen_edit"`. Weights setup:
    `python engines/setup_engines.py qwen` (listed in `engines/setup_engines.py` `ENGINES`,
    `install_qwen`, `engine_ready("qwen")`). `qwen_edit_hint()` names the setup command.
    Quantization: `llm_int8_skip_modules = ["transformer_blocks.0.img_mod", "proj_out"]` keeps
    those critical layers in bf16 (NF4 on them yields noisy/mottled edits). Measured on the
    RTX 5090 (NF4, 1024×768, 40 steps, true CFG 4.0): ~28.6 s load warm / ~99 s cold + 128.5 s
    sampling (~2.8 s/step, two transformer passes per step for true CFG), 166 s whole image job,
    peak VRAM 18,255 MiB.
  - `ai_edit_model="qwen_angles"` — **Qwen-Image-Edit-2511 + Multiple Angles LoRA**
    (`fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA`, Apache-2.0, 295 MB, rank 16, diffusers/PEFT
    keys `transformer.transformer_blocks…`): same engine/weights/quant/sampler as `"qwen"`, but the
    prompt is **composed** as `<sks> <azimuth> <elevation> <distance>` from
    `qwen_edit_angles_azimuth` (8 descriptors) / `qwen_edit_angles_elevation` (4) /
    `qwen_edit_angles_distance` (3) = 96 poses (`qwen_angles_prompt()` validates the
    descriptors; `ideogram_prompt` is ignored; stage stays `qwen_edit`, events `stage="qwen_edit"`);
    the LoRA at `qwen_angles_lora()` (`<engines>/apps/qwen/loras/qwen-image-edit-2511-multiple-angles-lora.safetensors`,
    fetched by `install_qwen` via `hf_hub_download`) is passed as `--lora <path> --lora-strength
    <qwen_edit_angles_strength 0.9>`; the helper does `pipe.load_lora_weights(path,
    adapter_name="adapter")` + `pipe.set_adapters(["adapter"], adapter_weights=[strength])` after
    the pipeline is built (PEFT LoRA on the 4-bit transformer) and exits 3 on failure.
    `qwen_angles_installed()` = engine + LoRA file; `qwen_angles_hint()` names the setup command.
    Measured (RTX 5090, 1024×768, 40 steps, strength 0.9, seed 0): LoRA attach 0.9 s, sampling
    122 s (~3.05 s/step), helper 274 s (load 124.6 s), whole image job 284 s, peak VRAM 18,255 MiB;
    `peft>=0.15` is required in `engines/venv_qwen` (`load_lora_weights` raises "PEFT backend is
    required" without it).
  - Both engines share `aive.stages.ideogram._run_helper(cmd, control, timeout, what,
    engine, tag)` (progress streaming, cancel/timeout kill tree). The UI group
    `GROUP_IDEOGRAM` = "AI image edit (Ideogram 4.6 / Qwen-Image-Edit 2511)" holds the **Model**
    selector (`ai_edit_model_combo`), the shared prompt/steps/seed and the engine-specific
    controls (Variant + Snapback = Ideogram only; Guidance = Qwen only; Azimuth / Elevation /
    Distance + LoRA strength + the composed-prompt preview = `qwen_angles` only, where the Edit
    prompt box is disabled;
    `_sync_ideogram_state` + `_sync_ai_model_defaults` move Steps 12↔40 on a model switch while
    it still holds the other model's default).
  Then
  the existing stage chain on a 1-frame stream with temporal stages disabled
  (`fi_enabled=False`, `depth_enabled=False`, `stereo_enabled=False`,
  `audio_enhance_enabled=False`, `scene_split=False`, `hdr_enabled=False`) —
  widescreen → upscale (frame models, per-frame engines, SDXL HiRes Fix) → face →
  QA; each stage's output dims folded via `output_dims()`; `encode_image()` →
  PNG / JPEG (q, 4:4:4) / WebP. Settings `image_output_format`, `image_quality`.
- **Workspace lifecycle**: the video job's workspace (`workspaces_dir()/<job_id>`:
  chunks, spools, the enhanced-audio temp) is removed at the end of the job — success,
  failure and cancel alike (`CheckpointStore.clear()` → `safe_rmtree`, retries for
  Windows file locks) unless `keep_workspace`; the audio pipeline deletes its work
  folder in `finally`; `purge_workspaces(keep, min_age_s=600)` runs in
  `run_gui.main()` at start-up to clear leftovers of killed runs (fresh folders and
  `keep_workspace` are respected). Artifact reports go to `reports_dir()/<job_id>/`
  (`%APPDATA%\ai-video-enhancer\reports`), not to the temp workspace.
  The `ideogram_*`, `ai_edit_model`, `qwen_edit_guidance` and `qwen_edit_angles_*` PipelineConfig
  fields are in
  `_NON_CONTENT_FIELDS` (video jobs ignore them; they never invalidate video resume). Image jobs finish on the
  **Preview** page in image mode: `PreviewPage.set_image_job(src, out)` shows the
  source (before) and result (after) in the split compare widget with a
  "Before: … → After: …" header (slider/timeline hidden).
- **Suggestion engine** (`aive.core.suggest`, pure Python): `analyze_media()` →
  facts (probe + first audio stream + noise score = 1.4826·MAD of the high-pass
  residual / 255 over up to 5 sampled frames); `suggest_for(facts, current,
  vram_gb)` → `Suggestion(key, title, detail, fields, checked, optional)` rows:
  upscale (scale from height, model from the current model or the ladder
  SeedVR2 → Real-ESRGAN → CUGAN filtered by `min_vram_gb`), interpolation (< 30 fps),
  temporal stability (noise ≥ 0.022), audio (AudioSR speech/basic when sample rate
  < 32 kHz, else denoise + 48 kHz), optional 3D row (never checked); audio tab:
  AudioSR vs denoise vs 48 kHz; image tab: upscale, pre-clean (noise), optional SDXL
  detail pass. `apply_suggestions()` merges the checked rows' fields.
- **Home workspace** (`aive/ui/pages/home_page.py`): media tabs (Video / Audio /
  Image — `TEMPLATE_SETS` in `presets.py`), queue filtered per tab, Analyze & suggest
  panel, and **no template cards**: under the queue the tab embeds the options of that
  media type in a scroll area. Video = a `SettingsPage(scroll=False, preset_keys=template_keys("video"))`
  with every group except `GROUP_ABOUT`; Image = `SettingsPage(scroll=False,
  preset_keys=template_keys("image"), groups=IMAGE_GROUPS)` where `IMAGE_GROUPS =
  (Upscale, SDXL HiRes Fix, Artifact detection & repair, Widescreen expansion, Face
  restoration, Image output)` (the Output group was split: `Output` = container/codec/
  CRF/audio passthrough/HDR10, `Image output` = format/quality); Audio = the compact
  audio panel (`audio_enh_cb`, output format, mode, denoiser, separator, AudioSR
  model/steps, Overtone variant/steps) whose rows are gated by `audio_mode_gates(mode)`
  in both this panel and the Advanced audio group: the selected mode's controls *and
  labels* stay enabled, every other mode's row is greyed (AudioSR Steps also when the
  model is `none`), the output format always stays enabled. Changes in the embedded
  page emit `options_changed` -> `MainWindow.on_home_options_changed` (collect ->
  settings -> reload Advanced + Home); audio-panel changes emit `settings_patch`; the
  embedded preset combos emit `preset_selected` -> `on_preset_changed`, which syncs all
  preset combos (`SettingsPage.set_preset_key`, no signal). `SettingsPage` gained
  `scroll=`, `preset_keys=`, `groups=` constructor args, `group_titles()`,
  `set_visible_groups()`, `_groups` (title -> QGroupBox) and a `_tight(combo, chars)`
  helper for long-labelled combos plus shortened checkbox labels so the options page
  minimum width is ~866 px (was ~1690 px -> horizontal scrolling on Home/Advanced).
  `_start_next()` picks the output extension by kind: `container` |
  `audio_output_format` | `image_output_format`.

---

## Spec 4: 2D-to-3D Conversion with Depth Anything V3 Local

### 4.1 Overview & Objective
Transform standard 2D video into immersive 3D stereoscopic video using local Depth Anything V3 (and Limbo/DAv2 streaming models) without requiring cloud APIs.

### 4.2 DIBR (Depth-Image-Based Rendering) Mathematical Formulation
Given an enhanced RGB frame $I(x, y)$ and normalized depth map $D(x, y) \in [0.0, 1.0]$ produced by Depth Anything V3:
1. **Disparity Map Calculation**:
   $$\Delta x(x, y) = S \cdot B \cdot (D(x, y) - C) \cdot W$$
   where:
   - $W$ is the video width in pixels.
   - $B$ is the baseline stereo separation factor (typical range: $0.01$ to $0.05$, corresponding to 1%–5% of screen width).
   - $C$ is the convergence plane ($0.0 \le C \le 1.0$, default $0.5$). Objects with $D(x, y) > C$ exhibit positive parallax and pop out towards the viewer; objects with $D(x, y) < C$ exhibit negative parallax and recede into the screen background.
   - $S$ is the sign control for left/right eye shifts.

2. **Stereo View Synthesis**:
   - **Left Eye View**: $I_L(x - \Delta x(x, y)/2, y) = I(x, y)$
   - **Right Eye View**: $I_R(x + \Delta x(x, y)/2, y) = I(x, y)$

3. **Disocclusion Inpainting & Occlusion Reasoning**:
   When foreground objects shift horizontally, background regions previously hidden behind them become exposed ("holes" / disocclusions).
   - Forward warping visits foreground pixels first so nearer content wins depth conflicts.
   - Hole filling (`inpaint_method`, default `"fast"`): `"fast"` = directional horizontal edge fill; `"edge_fill"` = explicit horizontal edge clamp; `"telea"` = OpenCV Fast-Marching Telea inpainting. There is no Navier-Stokes path.
   - Channel contract: `stereo3d.render_stereo_frame` takes **RGB** and returns RGB; the pipeline is BGR, so `depth_pass.render_stereo_bgr()` converts at the boundary (the Dubois anaglyph matrices are R/G/B — feeding BGR swaps red and blue).

4. **Supported 3D Stereoscopic Output Formats**:
   - **Half-SBS (Side-by-Side)**: Left view and Right view horizontally scaled to 50% width and concatenated side-by-side: output resolution is $W \times H$. (Compatible with Meta Quest Skybox, Virtual Desktop, 3D TVs).
   - **Full-SBS**: Full-resolution Left and Right views concatenated horizontally: output resolution is $2W \times H$. (VR headsets and 4K 3D displays).
   - **Anaglyph Red-Cyan**:
     Uses the Dubois least-squares photometric matrix to combine Left and Right views into a single standard video stream viewable on ANY standard display with red/cyan 3D glasses:
     $$\begin{pmatrix} R \\ G \\ B \end{pmatrix} = \begin{pmatrix} 0.456 & 0.500 & 0.176 \\ -0.040 & -0.038 & -0.016 \\ -0.015 & -0.021 & -0.005 \end{pmatrix} \begin{pmatrix} R_L \\ G_L \\ B_L \end{pmatrix} + \begin{pmatrix} -0.043 & -0.088 & -0.002 \\ 0.378 & 0.734 & -0.018 \\ -0.072 & -0.113 & 1.226 \end{pmatrix} \begin{pmatrix} R_R \\ G_R \\ B_R \end{pmatrix}$$
     Also supports Half-Color and Dubois-Optimized modes for reduced retinal rivalry.
   - **Over-Under (Top-Bottom)**: Left eye on top half, Right eye on bottom half: output resolution is $W \times H$ (Half-OU) or $W \times 2H$ (Full-OU).

---

## Spec 5: Face Restoration (CodeFormer / GFPGAN v1.4)

- **Stage**: `aive/stages/face/` — `aligner.py` (YuNet face detection, FFHQ-512 alignment, paste-back mask), `models.py` (CodeFormer / GFPGAN v1.4 wrappers), `stage.py` (`FaceRestoreStage`, runs after upscale, before QA).
- **Models** (manifest task `face`):
  - `face_yunet` — OpenCV Zoo YuNet detector (Apache-2.0); bundled at `assets/models/face/` or downloaded via the manifest entry.
  - `codeformer` — **default**. CodeFormer (NeurIPS 2022, sczhou), **S-Lab License 1.0 (non-commercial ⚠️)**. Official `codeformer.pth` loads strictly (515/515 keys, `weights_only=True`).
  - `gfp_transformer` — GFPGAN v1.4 clean StyleGAN2 generator (TencentARC, Apache-2.0). Official `GFPGANv1.4.pth` loads strictly (285/285 keys).
- **Architectures** are vendored under `aive/stages/face/_upstream/` (import lines adapted to a local BasicSR compat shim; weight layouts unchanged).
- **Restoration strength** (`face_fidelity`, default 0.90, range 0.1–1.0): **1.0 = full model output**, lower blends back toward the input face. (The previous code multiplied the paste mask by the knob a second time, so 1.0 never meant full strength.)
- **No silent fallback**: a missing or mismatched checkpoint raises; an untrained placeholder network is never run.
- **License**: S-Lab 1.0 (CodeFormer weights), Apache-2.0 (GFPGAN, YuNet) — personal-use app per D3; the NC item is flagged in the UI.

---

## Spec 6: Inference Backends

`inference_backend` (Settings → Hardware Acceleration, default `auto`):

| Backend | What it does | Models |
|---|---|---|
| `auto` | TensorRT when an engine can be built/found, else PyTorch-CUDA | all |
| `tensorrt` | TensorRT engines only (falls back to CUDA for models without a TRT path) | RIFE, SR frame models, SCUNet, deepDeband-f, depth (internal export) |
| `cuda` | PyTorch-CUDA always (reference path) | all |
| `onnx` | ONNX Runtime — **super-resolution frame models only** | SR frame models |

- **No Vulkan/NCNN backend.** The only Python binding (`rife-ncnn-vulkan-python`, last release 1.2.1) ships sdist-only (needs Vulkan SDK + SWIG + MSVC to build), exposes `Rife(gpuid, model).process(PIL, PIL)` at the t=0.5 midpoint only (no timestep, no `rife-v4.25` weights), and cannot honour `runner(img0, img1, t)`. The dead option and code were removed in Dec 2026.
- Manifest `backends` flags describe what is actually wired: `onnx: true` only on SR frame models; `vulkan` keys removed.
- Frame interpolation has exactly two real backends: TensorRT and PyTorch-CUDA. Selecting `onnx` (or any other value) for FI falls back to CUDA and logs it.


---

## Spec 7: SDR -> HDR10 (inverse tone mapping)

- **Option**: `hdr_enabled` + `hdr_peak_nits` (Settings -> Output; 600 / 1000 / 1500 / 2000 / 4000 nits). Applied at the **final encode**; encode-only settings do not invalidate GPU checkpoints.
- **Method** (algorithmic, the same chain FFmpeg Forge uses; no neural network):
  1. `zscale` SDR RGB full-range BT.709 -> PQ BT.2020, SDR white at 203 nits (ITU-R BT.2408), `npl=203` (`tin=iec61966-2-1:pin=bt709:min=bt709:rin=pc`, because the lossless FFV1 chunks are RGB).
  2. `format=yuv444p16le` + `lutyuv=y='...'` expands highlights on the PQ luma only (chroma untouched): decode PQ to nits, normalise to 203 nits, leave everything below 60% of SDR white linear, quadratic ramp up to the peak, re-encode PQ.
  3. `zscale=r=tv,format=yuv420p10le` -> x265 `main10` with `-color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc` and `x265-params ...:hdr10=1:repeat-headers=1:hdr10-opt=1:master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(<peak*10000>,50):max-cll=<peak>,<min(400, peak/2)>`.
- **Verified** (ffprobe on the 5 s end-to-end output): `pix_fmt yuv420p10le`, `profile Main 10`, tags `bt2020 / smpte2084 / bt2020nc`, mastering display `max_luminance 10000000/10000` (1000 nits), content light `max_content 1000 / max_average 400`.
- **Codec**: H.265 10-bit only; H.264 raises a clear error. NVENC HEVC gets the PQ/BT.2020 tags (NVENC does not write mastering-display SEI).
- **Not available here**: NVIDIA RTX TrueHDR (`truehdr_cuda`) — the installed ffmpeg builds (Gyan 9.1, the RTX build with `fruc_vulkan`) do not include the filter, and it needs the NVIDIA filter data package.

## Spec 8: Audio enhancement pass

- **Options**: `audio_enhance_enabled`, `audio_enhance_mode` (`denoise` | `upsample48k` | `denoise_upsample48k` | `loudnorm`), `audio_denoise` (`rnnoise_sh` | `rnnoise_mp` | `afftdn`), `audio_source` (optional external audio file). Encode-only: runs after the video encode and its output is stream-copied into the final file.
- **Implementation**: `aive/stages/audio/enhance.py`; one FFmpeg `-af` pass:
  - denoise: `arnndn=m=<RNNoise .rnnn model>` (neural; manifest task `audio`, ~297 KB, sha256 pinned) or `afftdn=nr=12:nf=-40:tn=1` (FFmpeg's own FFT denoiser, no model);
  - 48 kHz: `aresample=48000:resampler=soxr:precision=28,highshelf=f=12000:t=q:w=1:g=2`;
  - loudness: `loudnorm=I=-16:TP=-1.5:LRA=11` (EBU R128 streaming target).
  Output: AAC 256k in `.m4a` (MP4) or FLAC in `.flac` (MKV; a trailing `aresample=48000` re-chunks loudnorm's 192000-sample frames, which FLAC rejects).
- **Engine modes** (`separate_sr_remix` | `separate_sr_multichannel` | `overtone`): `aive/stages/audio/engine_audio.py` runs a helper per mode in its own venv. `overtone` (`mrfakename/overtone`, Apache-2.0, experimental; settings `audio_overtone_variant` base|small, `audio_overtone_steps` 1/2/4/8, default 2) runs `engines/helpers/engine_overtone.py` in `engines/venv_overtone` (py3.12, torch 2.10 cu128, overtone @ `61fa5b7`): FFmpeg decodes the input to 48 kHz float32 stereo, `Overtone.from_local(overtone-<variant>.safetensors/.json)` runs the flow-matching enhancer (cubic-compressed Mid/Side STFT, 2D Conv U-Net + Axial DiT, no vocoder; bf16 autocast on CUDA) and the helper writes a 48 kHz float32 WAV that `_encode()` turns into AAC 256k `.m4a` / FLAC. Weights in `engines/apps/overtone` (~62 MB + ~37 MB), checked by `overtone_installed()`; `python engines/setup_engines.py overtone`.
- **DeFormer** (`separate_sr_*` modes, `separator` = `deformer_m|deformer_s|deformer_paper|deformer_paper_adv`): `engines/helpers/engine_audio.py` patches `DeFormer._decode` with a slot-wise decoder (`make_slotwise_decode`: one of the 12 slot rows through the shared decoder at a time, per-slot readout once on the assembled batch — bit-identical to upstream, measured max |diff| = 0.0 on deformer_s) because the upstream batched decode reserves 25–30 GB and thrashes Windows shared memory (~80 s per 4 s window); patched: 0.96–2.6 s per window, 6.6–14 GB peak. Progress: `PROGRESS deformer window k/N` then `AudioSR <stem>`, `AudioSR <stem> ch c/2 chunk i/n`.
- **AudioSR chunking**: each mono channel runs in 10.24 s windows (`SR_CHUNK_S`, 5.12 s hop `SR_HOP_S`, linear crossfade via `crossfade_chunks`): a whole 232 s channel in one call reserves ~31 GB VRAM + 80 GB RAM (WDDM spill, > 1 h per channel, no progress); windows peak at ~27 GB and run at 2.5–4× realtime when warm. Progress is emitted per window; the app log shows every +2 % step.
- **Blocked**: AudioSR and Demucs (music separation / AI upmix) need `torchaudio`; the last release (2.11.1) has no build that loads against torch 2.12 (`libtorchaudio.pyd` fails to load — verified), and AudioSR additionally pins numpy <= 1.23.5 / transformers 4.30 with 6.2 GB weights.
