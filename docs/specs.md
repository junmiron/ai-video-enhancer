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
