# User Guide — AI Video Enhancer

A desktop app that upscales video with state-of-the-art AI models, adds frame
interpolation, and then **automatically detects artifacts introduced by those
AI stages and repairs them** — handing back a clean file plus a transparent
artifact report. Personal-use Windows app; requires an NVIDIA GPU (CUDA +
TensorRT).

```
input video ──► scene detection ──► [widescreen] ──► frame interpolation ──► upscale ──► [face restore] ──► artifact QA ──► encode ──► output
                    (cuts never crossed)   (optional)   (RIFE/GMFSS/M2M/EMA-VFI/FILM)  (SR models)    (optional)     (detect+repair)  (H.265 10-bit)
                                                                                                                                   │
                                                                                                              optional depth-map / 2D-to-3D pass
```

Stage order is configurable (interpolate-first vs upscale-first); widescreen
adaptation runs first when enabled, face restoration after the upscale stages,
and artifact QA always runs last, right before encoding.

---

## First launch

**If you downloaded the launcher (`ai-video-enhancer.exe`):** the first double-click
opens a small setup window and creates `_internal\` next to the exe (portable Python,
PyTorch/TensorRT or CPU-only wheels, app files — several GB, a few minutes). When it
finishes the app opens with the **Choose models to download** dialog: tick the packs
you want (Anime / Live-action / Depth & 3D / Face) — sizes and licences are shown — or
press *Skip for now*. Later launches start the app straight away; reopen the dialog any
time from **Settings → Download / manage models…**. If there is no NVIDIA GPU, setup
installs the CPU-only package set (no CUDA/TensorRT) and the app hides those backends.
If the NVIDIA driver is older than r580 the setup window asks you to update the driver
and retry. A broken runtime is rebuilt with `ai-video-enhancer.exe --repair`.

1. Start the app — the top banner shows your GPU and runtimes, e.g.
   `RTX 5090 — CUDA ready · TensorRT 11.x · VRAM 32 GiB`. If it says *No NVIDIA
   GPU detected*, AI models cannot run on this machine (the app will not queue jobs).
2. On the **Home** page, drop a video onto the window (or use *Browse*). Any model you
   skipped in the chooser is downloaded on first use (progress shown in the first-run
   card; weights are cached under `%LOCALAPPDATA%\ai-video-enhancer\models\` and
   never re-downloaded).
3. No video handy? Use **Generate sample clip** on the Home page to create a short
   anime-style test clip, then run *Fast Preview* on it to see the whole pipeline
   in under a minute.

## Basic workflow

The app handles three media types: **Video**, **Audio** (mp3 / wav / flac / m4a /
aac / ogg / opus) and **Image / photo** (png / jpg / webp / bmp / tif). **Home** is the
workspace; **Advanced** is the full settings page (everything Home can set plus every
detail option).

1. **Home** → pick a media tab (the tab follows the file you drop). Add files — they
   form a queue; each row shows its status and the source facts.
2. Set the options right below the file list: every tab shows the **Advanced options
   that apply to that media type** (no template cards) — the same controls as the
   **Advanced** page, one source of truth. The **Preset** combo at the top applies a
   ready-made set (see [Presets](#presets)); every control stays editable afterwards.
3. Or use **Analyze & suggest**: it reads the file's technical facts (resolution, fps,
   bitrate, audio sample rate/channels, a sampled-frame noise estimate) and your GPU
   VRAM, then proposes improvements as tickable rows with reasons — e.g. "Upscale x4
   — 320×240 source", "Interpolate 10 → 60 fps", "Pre-clean + deflicker + grain —
   sampled frames are noisy", "Audio: denoise + AudioSR speech → 48 kHz". Tick what
   you want and press **Apply suggestions**. Content type (anime vs live action) is
   chosen by the preset, not guessed.
4. Click **Enhance all**. The Processing page shows per-stage progress, overall
   ETA, VRAM/RAM meters and a live log. *Pause / Resume / Cancel* work at any
   time; cancelling is safe — finished jobs are never touched.
5. When done: the **Report** page shows what artifacts were found and fixed, and
   the **Preview** page lets you compare before/after frame-by-frame with artifact
   markers on the timeline. Single-image jobs open on the Preview page in an
   image before/after view (source vs result, split slider).

### Media types

| Tab | Input | What runs | Output |
|---|---|---|---|
| **Video** | mp4, mkv, mov, avi, webm, ts, m2ts, wmv, flv | the full video pipeline (upscale, interpolation, face, QA, widescreen, audio, 3D, depth) | video (`container`, `output_codec`, `crf`) |
| **Audio** | mp3, wav, flac, m4a, aac, ogg, opus, wma, aiff | audio enhancement only: RNNoise / afftdn denoise, 48 kHz resample, loudnorm, AudioSR + Demucs/DeFormer stems | audio-only file (`audio_output_format`: m4a AAC 256k, flac, wav, mp3, opus) |
| **Image** | png, jpg, webp, bmp, tif | optional Ideogram 4.6 AI edit (prompt → same-size edit) first, then the frame stages on the single image: widescreen, upscale (frame models + per-frame engines incl. SDXL HiRes Fix), face restoration, QA | PNG / JPEG / WebP (`image_output_format`, `image_quality`) |

**Video tab** — the full set of Advanced options, grouped exactly like the Advanced
page: Upscale (Pass 1 / Pass 2 + scale), SDXL HiRes Fix, Temporal stability (optimized
flow, pre-clean, Lanczos anchor, deflicker, grain), Frame interpolation, Artifact
detection & repair, Widescreen expansion, Face restoration (+ temporal workflow),
Depth map & 3D stereoscopy, Output (container, codec, CRF, audio passthrough, HDR10),
Audio enhancement, Advanced (scene cuts, workspace, stage order) and the inference
backend. The Preset combo lists the video presets, including *Old TV / VHS series* and
*Home video*. The About box (version, model manager, update check) stays on the
Advanced page only.

**Audio tab** — the compact audio panel (same fields as the Advanced audio group):
*Enhance the audio* checkbox, **Output** format (m4a / flac / wav / mp3 / opus),
**Mode** (denoise / 48 kHz upsampling / denoise + 48 kHz / loudnorm / separate stems +
AudioSR remix or multichannel / Overtone), **Denoiser** (RNNoise gentle/stronger,
afftdn), **Separator** (Demucs or a DeFormer checkpoint), **AudioSR model** (basic /
speech / none) + **Steps**, and **Overtone** (base / small) + **Steps**. Only the
selected mode's options are enabled — the rows of the other modes (controls *and*
labels) are greyed out: denoiser for the denoise modes, separator + AudioSR model for
the `separate_sr_*` modes (Steps also greys out when the AudioSR model is `none`),
Overtone variant + steps for the `overtone` mode, nothing extra for `upsample48k` /
`loudnorm`. The Output format always stays enabled. Leave *Enhance the audio* off to
just convert the format. *Analyze & suggest* still works on the Audio tab.

**Image tab** — the Advanced groups that apply to a single image: Upscale, SDXL HiRes
Fix, Artifact detection & repair, Widescreen expansion (incl. the Ideogram 4.6 Outpaint
LoRA mode), Face restoration, **AI image edit** (Ideogram 4.6 / Qwen-Image-Edit 2511,
incl. the Multiple Angles camera-view LoRA) and **Image output** (PNG / JPEG / WebP +
quality). Its Preset combo lists the
image presets: *Anime image x2*, *Photo restore x4*, *Old photo (face + denoise)*, *AI
detail pass (SDXL HiRes Fix 1×)*.

**AI image edit** (image files only, runs before widescreen / upscale / face) — group
*AI image edit (Ideogram 4.6 / Qwen-Image-Edit 2511)*: tick *Enable AI image edit*, pick the
**Model** (**Ideogram 4.6 dev**, **Qwen-Image-Edit 2511** or **Qwen-Image-Edit 2511 —
Multiple Angles LoRA**, which composes its own prompt — see below), write the **Edit prompt**
(describe one change, e.g. "make the sky a sunset, keep everything else the same"), **Steps**
(12 for Ideogram, 40 for Qwen — switching the Model moves the spin to that model's default
unless you changed it) and **Seed**. The image comes back at the same size. When the job
finishes the app opens the **Preview** page with the before/after split view.

- **Ideogram 4.6 dev** (the former default): pick the **Variant** (`fp8` — 21 GB, default, or
  `nf4` — 14 GB, lowest VRAM) and leave *Keep unedited pixels exact (snapback)* on so pixels
  the edit did not touch are copied from the source.
- **Qwen-Image-Edit 2511** (`Qwen/Qwen-Image-Edit-2511`, Apache-2.0): a 20B MMDiT with a
  Qwen2.5-VL-7B text encoder — 40 steps, **Guidance (true CFG)** 4.0 (the card's value, with a
  blank negative prompt). The 58 GB of BF16 weights do not fit a 32 GB card, so the
  transformer is loaded as **4-bit NF4** and the components (text encoder → transformer → VAE)
  share the GPU one at a time. The *Variant* and *Snapback* controls belong to Ideogram and
  grey out for Qwen. Setup: `python engines/setup_engines.py qwen` (public weights, no login).
  Measured on the RTX 5090 (NF4 transformer, 1024×768 → 1024×768, 40 steps, true CFG 4.0):
  **~30 s load (warm disk) + ~128 s sampling** (≈2.8 s/step, 40 steps take two transformer passes
  each because of true CFG), 166 s for the whole image job, **peak VRAM ≈ 18 GB**; the first
  cold run loaded the 54 GB in ~99 s. The critical layers (`transformer_blocks.0.img_mod`,
  `proj_out`) are kept in bfloat16 — quantizing them to NF4 destroys the output (noisy images).
- **Qwen-Image-Edit 2511 — Multiple Angles LoRA** (`fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA`,
  Apache-2.0, 295 MB): the same Qwen-Image-Edit-2511 model plus a **camera-view LoRA** that
  re-shoots the subject from another viewpoint — **96 poses** = **Azimuth** (8: front view,
  front-right quarter view, right side view, back-right quarter view, back view, back-left
  quarter view, left side view, front-left quarter view) × **Elevation** (4: low-angle shot,
  eye-level shot, elevated shot, high-angle shot) × **Distance** (3: close-up, medium shot,
  wide shot), and **LoRA strength** (the card: 0.8–1.0, start at 0.9). The LoRA's prompt format
  is fixed (`<sks> azimuth elevation distance`), so the app composes it for you: the grey line
  under the controls shows the exact prompt, e.g. `<sks> right side view high-angle shot medium
  shot`, and the **Edit prompt** box greys out (switching the Model back to Qwen-Image-Edit 2511
  re-enables it). It works best on a clear subject — an object, product, person or building —
  with good lighting; a flat landscape has no canonical "other side". Same weights, NF4 setup,
  steps and guidance as Qwen-Image-Edit 2511; `python engines/setup_engines.py qwen` also
  downloads the LoRA into `engines/apps/qwen/loras/`. The app passes it to diffusers as
  `pipe.load_lora_weights(...)` + `pipe.set_adapters(["adapter"], adapter_weights=[strength])`.
  Measured on the RTX 5090 (1024×768, 40 steps, strength 0.9, seed 0): the LoRA attaches in
  **0.9 s**, sampling takes **122 s** (≈3 s/step), the whole image job **284 s** with a 125 s
  model load (warm loads vary 34–125 s with the disk cache), **peak VRAM 18.3 GB**; the test
  image rotated to a high right-side view with the object unchanged and no noise.

> Speed on the RTX 5090 (fp8, 768×512, 12 steps): about **3 minutes per image** — ~2.5 min
> loading the 17 GB of weights + ~20 s generating — peak VRAM ≈ 23 GB. The model is loaded
> fresh for every job and released right after, so it never shares VRAM with the upscale /
> face stages.
>
> The Ideogram 4.6 weights are **gated** on Hugging Face and the model is under the
> Ideogram 4.6 Non-Commercial licence (commercial use only below US$1M annual revenue).
> One-time setup: open https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8 (or
> `-nf4`) and click **Agree and access repository**, then run `hf auth login` (or set
> `HF_TOKEN`), then `python engines/setup_engines.py ideogram` (add
> `AIVE_IDEOGRAM_VARIANT=nf4` for the nf4 weights). Without the login the job stops with
> a hint telling you exactly this. The bf16 repo (38 GB) does not fit a 32 GB GPU.
>
> Qwen-Image-Edit-2511 runs in its own venv (`engines/venv_qwen`: diffusers 0.43
> `QwenImageEditPlusPipeline` + bitsandbytes); its weights are public under Apache-2.0
> (≈58 GB on disk) — `python engines/setup_engines.py qwen` (this also fetches the public
> **Multiple Angles LoRA**, 295 MB, into `engines/apps/qwen/loras/`).
>
> The same setup also fetches the public **Outpaint LoRA**
> (`ausboss/Ideogram-4.6-Dev-Outpaint-LoRA`, 212 MB, into
> `engines/apps/ideogram/loras/outpaint/`) used by the image widescreen mode
> *Generative Outpaint — Ideogram 4.6 Outpaint LoRA*; it runs under the same Ideogram
> Non-Commercial licence.

### Temp files

Everything temporary is removed when a job ends (success, failure or cancel):

| Job | Temp folder | Cleared |
|---|---|---|
| **Audio** (Audio tab) | `<folder of the original>/<name>_aive_tmp/` — the enhanced audio (`audio_enhanced.flac`, the stem engine's `enhanced.wav` + `stems/`) is generated **next to the original file**; the final `<name>_enhanced.<fmt>` lands in the same folder | when the job ends |
| **Video** | `%APPDATA%\ai-video-enhancer\workspaces\<job id>\` — lossless segment chunks, spools, the enhanced audio track (deleted right after it is muxed into the final encode) | when the job ends |
| **Image** | system temp (`aive_ideogram_*`, only for the Ideogram 4.6 step) | when the step ends |

Artifact-QA reports are **not** temp: they are kept in
`%APPDATA%\ai-video-enhancer\reports\<job id>\artifact-report.json / .png`. If the app is
killed mid-job, the workspace folder it left behind is cleared at the next start (folders
touched in the last 10 minutes are skipped in case another instance is running). Turn on
*Keep lossless workspace chunks* (Advanced) to keep a workspace.

## Presets

Presets set sensible defaults for a content type; every field stays overridable in
the settings panel, and your tweaks survive switching presets for unrelated groups.

| Preset | Upscale | Interpolation | QA | Encode | Notes |
|---|---|---|---|---|---|
| **Anime** (default) | ShuffleCUGAN x2 | RIFE 4.25 → 60 fps, light de-duplication of held frames | auto + AI repairs | H.265 10-bit anime profile, CRF 19 | Interpolate-first (fast, TAS-proven order). Depth model when enabled: Limbo v2 |
| **Live Action** | Real-ESRGAN x4plus (x2) | RIFE 4.25 → 60 fps, no de-duplication | auto + AI repairs | H.265 10-bit anime profile, CRF 19 | Upscale-first: RIFE runs at target resolution for best motion fidelity (slower). Depth model when enabled: Depth-Anything V2 Small |
| **Mixed / Unknown** | Real-ESRGAN x4plus (x2) | RIFE 4.25 ×2 multiplier | auto + AI repairs | H.265 10-bit anime profile, CRF 19 | Safe defaults when content type is unclear |
| **Old TV / VHS series** | SeedVR2 x2 (single pass) | RIFE 4.25 → 60 fps, after the upscale | auto (no AI repairs) | H.265 10-bit anime profile, CRF 18 | Temporal-stability flow for old/VHS sources: pre-clean, anchor blend, deflicker, grain, audio denoise to 48 kHz |
| **Home video** | Real-ESRGAN (upscale first) | RIFE 4.25 → 60 fps | auto with repairs | H.265 10-bit anime profile, CRF 19 | Home / family footage, audio denoise to 48 kHz |
| **Optimized end-to-end** | SeedVR2 x2 (single pass) | RIFE 4.25 → 60 fps, after the upscale | auto (no AI repairs) | H.265 10-bit anime profile, CRF 17 | Temporal-stability flow: pre-clean hqdn3d, Lanczos anchor blend 0.20, deflicker, film grain 1.5% (see below) |
| **Fast Preview** | ShuffleCUGAN x2 | off | detect-only (report, no repairs) | NVENC H.265 10-bit, CRF 23 | Quick test run before committing to a long job |

## Optimized end-to-end flow (temporal stability)

Per-frame upscalers can hallucinate slightly different fine detail from frame to
frame (hair, foliage, skin pores, grain) — visible as temporal flicker. The
**Optimized end-to-end** preset (and the *Temporal stability* settings group) runs
the stabilising chain, and every piece is also available on its own:

1. **Pre-clean** (`hqdn3d` at decode, before any upscale) — gentle spatial+temporal
   denoise so compression shimmer and mild noise are not amplified by the upscaler.
   Strength 1.0 = `hqdn3d=1.5:1.5:6:6`; 0.5 is subtler, 2.0 stronger.
2. **Temporal upscale, one pass** — SeedVR2 x2 looks at neighbouring frames; one
   2× pass flickers less than chaining two aggressive 2× passes.
3. **Lanczos anchor blend** — the upscaled frame is blended with the plain Lanczos
   upscale of the source (0.20 = 20% anchor) so static text/geometry stays put.
4. **Interpolation after the upscale** — with the optimized flow the stage order is
   always *Upscale → Interpolate* (RIFE then sees the final frames).
5. **Deflicker + film grain on the final encode** — FFmpeg `deflicker` smooths
   residual luminance pulsing; 1–2% fine grain (`noise=alls=15:allf=t+u` at 1.5%)
   masks remaining micro-flicker. Encode at high bitrate (H.265 10-bit, CRF 17).

Settings → **Temporal stability (optimized end-to-end flow)**:

- **Optimized end-to-end flow** — master switch: forces *Upscale → Interpolate* and
  enables pre-clean, the 0.20 anchor blend, deflicker, grain and (when face
  restoration is on) the temporal-stable face workflow. Ticking it mirrors those
  controls; unticking leaves them as they are, so you can keep tuning pieces.
- **Pre-clean temporal denoise (hqdn3d)** + Strength, **Lanczos anchor blend**
  (0–0.40), **Deflicker** + Window (2–30 frames), **Film grain** + Strength %
  (0.5–5.0) — each independently usable with the flow off.

The preset also sets the recommended model/encode choices (SeedVR2 x2, RIFE to
60 fps, AI repairs off, H.265 10-bit CRF 17) — change any of them freely; the flow
still applies. Pre-clean and the anchor blend change the chunk content (they
invalidate a resumed job when changed); deflicker and grain are final-look only.

## Settings reference

### Upscale
- **Enable upscaling** — off = pass-through at source resolution.
- **Model** — see [Models](#models-and-licenses). Hover any entry for its license and notes; `✓` means the weights are already cached.
- **Scale** — target output scale. When it is an exact power of the model's native scale (e.g. ×4 or ×8 on an x2 model), the app chains that many AI passes so every step gets real super-resolution detail (true Nx) rather than one pass + resample. Any other target runs a single pass at the native scale, then a high-quality LANCZOS resize to the requested size (e.g. the Live Action preset runs the x4 Real-ESRGAN model at a 2× target).
- **Pass 1 / Pass 2** — the upscale path is two configurable passes (model + scale each); tick *Enable second pass (Multi-Pass Staging)* to run Pass 2 after Pass 1. The intermediate frames are spooled to disk and the first model is unloaded before the second loads, so two SR models never share VRAM.
- **Temporal clip models** (VRT x4, RVRT x4, BasicVSR++ x4) run windowed over the clip with overlap crossfades; they are CUDA-only and slower than the frame models.

### Frame interpolation
- **Mode: Target FPS** — pick a target frame rate (24/30/50/60/120); the app computes the needed multiplier per scene.
- **Mode: Multiplier** — fixed ×2 / ×3 / ×4 on top of the source rate.
- **Model** — RIFE 4.25 family (with a *Quality* selector: Lite / Balanced / Heavy), GMFSS, M2M, AMT-S / AMT-L, EMA-VFI or **FILM** (large-motion transformer; official TorchScript model, fp16 on GPU — ~2.9 GiB at 1080p, ~11.3 GiB at 4K, with automatic tiled inference when free VRAM is short). Any multiplier works with all models (continuous timestep); FILM is the slowest per pair.
- **De-duplicate held frames (threshold)** — anime often holds identical frames; values >0 skip interpolating pairs that differ by less than the threshold (Anime preset: 0.01).

### Widescreen expansion (optional)
Converts non-widescreen sources (4:3, 1:1, vertical) to 16:9 or 21:9 without black bars. Runs first in the chain.
- **Smart Anamorphic** — keeps a centred plateau at an exact 1:1 horizontal scale and stretches only the margins smoothly (up to 4× at the frame edge). The plateau is limited by geometry: with the 4× edge-stretch cap the 1:1 zone covers about a third of the width for 4:3 → 16:9 (the log line in the Processing page states the effective percentage); targets more than ~1.6× wider than the source fall back to plain horizontal scaling.
- **Ambient Outfill** — original centred at its true aspect ratio, wings filled with a blurred, dimmed copy and soft drop-shadows.
- **Mirror Outfill** — wings are the mirrored adjacent margins, cross-faded at the seam (a reflection, not generative outpainting).
- **Generative Outpaint — LTX-2.5 In-Outpainting IC-LoRA (WanGP)** — real generative expansion of the whole clip with LTX-2.5 22B and the In-Outpainting IC-LoRA through the LTX engine (`python engines/setup_engines.py ltx`). Runs per clip in ~2 s windows; measured **~22.5 GiB VRAM** at the default 1280x704 canvas on a 32 GB card (about a minute per 2 s window). "Outpaint prompt" optionally des
- **Generative Outpaint — Ideogram 4.6 Outpaint LoRA (images only)** — expands a *single image* to the target aspect with **Ideogram 4.6 Dev + `ausboss/Ideogram-4.6-Dev-Outpaint-LoRA`** (rank-32 adapter, 212 MB, fetched by `python engines/setup_engines.py ideogram`; same engine and licence as the Ideogram edit). The picture is padded with flat gray `#808080` to about **1.4 MP** on a 32-px grid (the size the LoRA was trained on), the canvas is given to the model with the LoRA's trigger instruction *"Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged."* (+ the optional *Outpaint prompt* sentence about what belongs in the new area), 12 steps, **LoRA strength 0.5** (1.0 also works), then Snapback puts the original pixels back (24 px blend, tone matched). The result is resized to the target size and your original is pasted back at full resolution. The Mode list offers it only for images — a video job using it stops with a clear error (use the LTX outpainting mode for video). Limits from the LoRA's author: a face cut by the frame edge cannot be known (keep faces inside), very large extensions need a second pass on the result, canvases above ~1.5 MP are untested, and not every seed is clean. Measured on the RTX 5090 (fp8, 1024×768 photo → 1368×768, canvas 1376×768 = 1.06 MP, 12 steps, strength 0.5, default prompt): **~152 s weight load + ~27 s sampling** (215 s for the whole image job), peak VRAM ≈ 23.5 GB; the source area comes back unchanged (mean difference 0.05/255), the wings contain no gray (0.03 % pixels) and the 24 px seam is invisible at 1:1.cribes only the new wings (empty → neutral continuation prompt); "Outpaint canvas" picks the generation resolution (Auto ≈ 1 MP for the aspect); "Seed" fixes the sampling. The result is downscaled to the stage's target size, so the later upscale stage still decides the final resolution. Needs ~1.3 GB extra for the IC-LoRA if not already present (downloaded by the engine).

### Face restoration (optional)
Runs after the upscale stage, before QA.
- **Model** — *CodeFormer* (default; S-Lab licence, non-commercial ⚠️) or *GFPGAN v1.4* (Apache-2.0). Faces are detected with YuNet and aligned to the 512-px face crop before restoration, then blended back.
- **Restoration strength** — 1.0 = full model output, lower values blend back toward the original face (default 0.90).
- **Temporal-stable face workflow** (checkbox, off by default; the checkbox and its sliders are greyed out until *Enable AI face restoration* is ticked — ticking only the workflow does nothing, because the face stage only runs when AI face restoration is on): per-frame face restoration can flicker because the model "re-invents" pores, hair and expression details on every frame. With the workflow on, each detected face is tracked across frames (bbox IoU) and: (1) **pre-clean** — the aligned crop is blended with the previous frame's crop of the same face (motion-adaptive, default strength 1.0) so the restorer sees a temporally consistent input; (2) restore; (3) **anchor blend** — the restored crop is blended with the un-restored aligned crop (default 0.15) to keep identity/structure; (4) **temporal smooth** — the restored crop is blended with the previous frame's restored crop (default 0.35). All weights drop to ~0 when the face moves or changes a lot, so motion is never smeared. Off = the classic per-frame restore. The *Optimized end-to-end* preset and the optimized flow checkbox also switch this on.
- The official checkpoints are required and hash-checked; a missing/corrupt file raises a clear error instead of running an uninitialised network.

### Artifact detection & repair
The differentiator stage. Runs after upscale+interpolation, before encoding.
- **Mode:**
  - *Auto* — detect everything and apply repairs automatically.
  - *Detect only* — measure and report, never modify frames (Fast Preview uses this).
  - *Manual* — you choose which artifact types are active via the checkboxes.
- **Sensitivity sliders** (per artifact, %): higher = more aggressive detection.
  Defaults (50%) were calibrated so that on clean content false positives stay
  under ~10% while injected artifacts are caught at ≥90%.
- **AI repairs** — enables learned repair models (SCUNet for flicker, deepDeband-f
  for banding) with automatic CV fallback when VRAM or weights are unavailable.
  Line-art repair (FastLineDarken) is pure OpenCV and always available.
- **Show report on completion** — jump straight to the Report page when a job finishes.

### Depth map (optional)
Generates an extra depth output *after* the enhanced file is written (a failure
here never loses your enhanced video).
- **Model**: Limbo v1/v2 (anime-tuned, temporally consistent streaming),
  Depth-Anything V2 Small (per-frame, general content), or experimental
  Depth-Anything-3 small/base.
- **Output**: 10-bit grayscale MP4 (`<name>_depth.mp4`) or lossless 16-bit PNG
  sequence (`<name>_depth/`).
- **Quality** (per-frame models): high / medium / low inference resolution.
- **Window** (streaming models): 4/8/16/32 frames — larger windows are smoother
  over time but slower and more VRAM-hungry.
- **2D-to-3D stereoscopy** (optional, uses the same depth pass): *Convert 2D to 3D
  stereoscopic video* renders a left/right view pair (DIBR, disparity from the depth
  map) and writes `<name>_3d.mp4` next to the depth output.
  - **3D Format**: Half Side-by-Side (3D TV / VR), Full Side-by-Side (2W × H),
    Red-Cyan Anaglyph (Dubois; viewable on any screen with red/cyan glasses),
    Half or Full Over-Under (Top-Bottom).
  - **Separation** (0.005–0.10, default 0.02) — parallax strength; **Convergence**
    (0.0–1.0, default 0.50) — depth plane that stays stationary on screen.
  - Disocclusion holes behind shifted foreground are filled (horizontal edge fill by
    default; Telea inpainting selectable in the config).

### Output
- **Container**: MP4 or MKV.
- **Codec**: *H.265 10-bit (x265, anime profile)* — default; tuned for flat-color
  content (`aq-mode=3`, measured +1.3 dB SSIM vs the stock preset). *NVENC* is much
  faster with slightly lower quality. *H.264* for maximum compatibility (8-bit).
- **Quality (CRF)**: 0–51, lower = better; the label next to it estimates output size.
  CRF 19 is the default — visually lossless for anime at reasonable sizes.
- **Audio passthrough**: keeps your original audio track untouched (no re-encode).

### Advanced
- **Scene-cut detection** — never interpolate across a cut (always on in practice;
  interpolation runs per scene segment).
- **Keep lossless workspace chunks** — debugging aid; off by default. When off, a job's temp
  workspace is deleted the moment the job ends (success, failure or cancel) and leftovers from a
  killed app are cleared at the next start (see *Temp files* below).
- **Stage order**: *Interpolate → Upscale* (fast, TAS-proven for anime) or
  *Upscale → Interpolate* (max motion detail on live action; slower and more VRAM).
- **Inference engine** (Hardware Acceleration group): *Auto* (TensorRT where an
  engine exists, PyTorch-CUDA otherwise — the default), *TensorRT*, *PyTorch CUDA*,
  or *ONNX Runtime* which applies to **super-resolution frame models only** (frame
  interpolation, restore, depth and face always run on TensorRT/CUDA). There is no
  Vulkan backend.

### About
Version info and a manual *Check for updates* button (update channel not yet
configured — it will tell you so).

## Reading the artifact report

The Report page shows one row per artifact type found in the job:

| Column | Meaning |
|---|---|
| **Type** | One of the seven detectors below. |
| **Count** | How many frames had a finding for this artifact. |
| **Severity** | Worst detector confidence on any frame: `minor` < 0.3 · `low` ≥ 0.3 · `medium` ≥ 0.5 · `high` ≥ 0.7. |
| **Repair applied** | The dominant repair method used (most frequent across frames). |
| **Before → After** | The detector's own metric re-measured after the repair — a drop means the fix worked; this is the app verifying its own work, not just applying it blindly. |

The seven artifacts and how they're repaired:

| Artifact | What it is (and why AI stages cause it) | Repair |
|---|---|---|
| **Flicker** | Temporal noise in regions that should be static — super-resolution models re-hallucinate fine detail independently per frame. | SCUNet denoise on flagged static regions (AI), else temporal smoothing. Original (non-interpolated) frames are never judged for ghosting/flicker caused by their own motion. |
| **Ghosting** | Double-exposure smearing where interpolation blended two very different frames — typical of RIFE-class models at extreme fast motion or occlusion boundaries. | Neighbor-blend toward the better-matching source frame (flow-corroborated). |
| **Banding** | Visible steps in smooth gradients after 8-bit-style quantization / aggressive denoising. | deepDeband-f on flagged plateau regions (AI), else dither-based deband. |
| **Halo / ringing** | Overshoot rings around high-contrast edges from strong SR models. | Edge-soften on the halo mask. |
| **Line-art** | Anime line art that got blurred, broken or shifted by interpolation/SR. | FastLineDarken (exact port of TAS's CV filter) — re-darkens and thins lines against the source as ground truth. |
| **Color drift** | Per-scene color shift relative to a scene reference frame. | Color-match back toward the reference. |
| **Regression frame** | A single frame whose overall image quality (IQA z-score vs its neighbors) dropped — e.g. an encode hiccup or bad interpolation slot. | Temporal stabilization / re-blend with neighbors. |

Export buttons write a machine-readable **JSON** report and a summary **PNG**
next to your output (`<name>_report.json` / `.png`).

## Models and licenses

All models are open weights; the app is personal-use, so non-commercial (NC)
weights are acceptable here per project decision D3 — they carry a ⚠️ badge in
the UI tooltips. Full audit with verification dates: [docs/licenses.md](licenses.md).

**Upscale (x2 unless noted)**

| Model | License | Backend | Notes |
|---|---|---|---|
| ShuffleCUGAN x2 | arch MIT; weights personal use | TRT + CUDA | Anime default. Tiny, fast, anime-tuned. |
| Fallin soft / strong | arch MIT; weights personal use | TRT + CUDA | Same CUGAN arch, different weights — softer vs stronger detail. |
| SPAN V2 (Modern Spanimation) | arch Apache-2.0; weights personal use | TRT + CUDA | Higher quality than CUGAN-class; slightly more edge overshoot on extreme contrast. |
| Cyte V1 SuperUltraCompact | arch Apache-2.0; **weights CC BY-NC 4.0 ⚠️** | TRT + CUDA | Ultra-light (fastest of the lineup). |
| OpenProteus Compact i2 | arch Apache-2.0; weights personal use | TRT + CUDA | Good speed/quality balance. |
| Real-ESRGAN x4plus | code BSD-3; **weights non-commercial ⚠️** | TRT + CUDA | Live-action default (x4 model, run at 2×). Battle-tested SR+denoise. |
| HAT x4 | Apache-2.0 / MIT (XPixelGroup) | CUDA (ONNX/TRT fallback) | Hybrid Attention Transformer — strongest detail/texture reconstruction; slowest frame model. |
| SwinIR x4 | Apache-2.0 (JingyunLiang) | CUDA (ONNX/TRT fallback) | Swin transformer restoration; robust against ringing on compressed sources. |
| VRT x4 / RVRT x4 | BSD-3 (JingyunLiang) | CUDA only | Temporal video-restoration transformers — run windowed over the clip (VRT window 6 frames overlap 2, RVRT 16/4); slow, clip-level temporal consistency. |
| BasicVSR++ x4 | Apache-2.0 (OpenMMLab) | CUDA only | Recurrent video-restoration model, windowed (16 frames, overlap 4). |
| RealBasicVSR x4 | Apache-2.0 (OpenMMLab) | CUDA only | Recurrent video restoration with an iterative image-cleaning module + BasicVSR propagation (SPyNet flow), windowed (16 frames, overlap 4); EMA weights loaded. Real-world degraded footage. |
| NERVE x2 / x4 | Apache-2.0 (Phips/NERVE) | TRT + CUDA | Lightweight norm-free Conv-ReLU-Conv SR (0.7M / 1.8M params, ~7 MB weights); very fast, clean ONNX/TRT export. "OptiPulsar" in FFmpeg Forge. |
| DAT x4 / DAT-2 x4 | Apache-2.0 (zhengchen1999/DAT) | CUDA fp32 (ONNX fp32) | Dual Aggregation Transformer (ICCV 2023) — strongest transformer detail; runs fp32 because the fp16 graph overflows to NaN. Input padded to multiples of 32. |
| DAT-S x4 / DAT-light x4 | Apache-2.0 (zhengchen1999/DAT) | CUDA / TRT + CUDA | Smaller DAT variants: DAT-S (window 8×16, pad 16) and DAT-light (60 ch, 18 blocks, pixelshuffledirect) — fp16-safe. |
| RelayVSR x4 ("RazorNext") | Apache-2.0 (kopperx/RelayVSR) | own venv `engines/venv_relayvsr` | Collaborative streaming 4x real-world video SR (Wan keyframes + Flash decoder). Install: `python engines/setup_engines.py relayvsr` (10.2 GB weights). |
| VOSR 2.0 x2 ("VisionNext") | Apache-2.0 (cswry/VOSR) | own venv `engines/venv_vosr` | One-step DiT video SR x2 (Qwen-Image VAE + DINOv2 + tiled latent inference + wavelet colour fix). Install: `python engines/setup_engines.py vosr` (~7 GB). |
| Kandinsky-6-SR x2 / x4 | MIT (Kandinsky Lab) | own venv `engines/venv_kandinsky` | KVAE + latent upscaler + 2-step DiT; clips of 121 frames with 8-frame cross-fade. Install: `python engines/setup_engines.py kandinsky` (~17.5 GB). |
| Kandinsky ImageSR 2.0 Flash x2 / x4 | MIT (Kandinsky Lab) | same `engines/venv_kandinsky` | One-step, prompt-free image SR (2B, creativity 4, sliding 31×31 attention) applied per frame — fast detail enhancer, no temporal model. Same install command (+4.3 GB weights). |
| LTX-2.5 x2 (WanGP) — Refine Details | WanGP / LTX-2 Community licences | own venv `engines/venv_ltx` | **Refine Details IC-LoRA** through WanGP video post-processing: keeps framing/colour, rebuilds fine texture in overlapping tiles (default *Gentle*: 3 steps from the source). Set *LTX-2.5 video upscale → Mode* to *Pixel upscaler* only for a creative re-render (it invents detail). Models download on first use; install: `python engines/setup_engines.py ltx`. |
| SDXL HiRes Fix x2 / x4 | CreativeML OpenRAIL++-M (SDXL base 1.0) | own venv `engines/venv_diffusion` | Detail pass: Lanczos x2/x4 then tiled SDXL img2img at low denoise (Ultimate SD Upscale style) — adds crisp texture while keeping composition. Best as the last pass after a real upscaler. Install: `python engines/setup_engines.py diffusion` (~7 GB SDXL base fp16). |
| SeedVR2-3B *(experimental)* | Apache-2.0 (ByteDance) | CUDA only | One-step diffusion video restoration transformer — runs temporal clips through a Video-VAE + NaDiT denoise with wavelet color-fix blending onto the input frames. Highest quality/detail but heavy (~14 GB weights across 4 files, ≥12 GiB free VRAM; slowest of the lineup). See [docs/seedvr2.md](seedvr2.md) for how it works and its status. |

**LTX-2.5 upscale — how to activate it.** In *Advanced → LTX-2.5 video upscale* (also on the Home video tab) tick
**Enable LTX-2.5 video upscale pass** and pick the *Scale* (1× = detail only, 2×). That adds the `ltx25_x2`
model as an upscale pass — after the AI-upscale passes if *Enable AI upscaling* is on, or alone when it is off;
the same thing happens if you leave the checkbox off and simply pick `LTX-2.5 x2` in *Pass 1 Model* under
*Enable AI upscaling*. While neither is true the LTX options stay greyed out (they do nothing). One of two very
different methods runs, chosen in *Mode*:

- **Refine details (default)** — the *Refine Details IC-LoRA*: the clip is Lanczos-upscaled, then fine texture
  and edges are rebuilt in overlapping 1024×576 tiles fused at every step; framing, exposure and colour stay
  the same. *Gentle* (default, 3 steps from the source) is the most faithful; untick it to rebuild detail
  from noise in 8 steps (more detail, more freedom — the official ComfyUI graph). Slow: a 2 s clip takes about
  a minute at 640×360 → 1280×720 on the RTX 5090 (about 4 GB VRAM with the default low-VRAM profile).
- **Pixel upscaler (creative)** — the *Pixel Spatial Upscaler*: a generative re-render that invents detail
  (extra objects, altered text/faces). Use it only for artistic effect, never for restoration.

*Style prompt* describes the look only (sharpness, texture, grain, light); do not name objects — every tile
receives the whole prompt. *Window* (frames refined together, 97 = the training clips) and *Tiles per call*
(0 = auto) cap VRAM; higher tiles = faster, same result.

**Frame interpolation**

| Model | License | Backend | Notes |
|---|---|---|---|
| RIFE 4.25 (Lite / Balanced / Heavy) | MIT | TRT + CUDA | Default for all content. Fast (~24 ms/call @720p on a 5090). Any multiplier. |
| GMFSS | code MIT; **weights unlicensed ⚠️** | CUDA only | Experimental, anime-oriented quality; ~4× slower than RIFE per call. |
| M2M | **Adobe Research License (non-commercial) ⚠️** | CUDA only | Experimental; slowest per call but its per-pair flow reuse makes it efficient at high multipliers (4×–8×). |
| AMT-S / AMT-L (CVPR'23) | code CC BY-NC 4.0; weights CC BY-NC-SA 4.0 ⚠️ | CUDA only | Experimental anime/large-motion interpolator (all-pairs multi-field transforms). S = fast default, L = higher quality/slower. No TensorRT path (correlation volume + warp aren't exportable); fp16 below UHD / fp32 above. |
| EMA-VFI (CVPR'23) | MIT / Apache-2.0 | CUDA only | Inter-frame cross-attention transformer for large motion; safetensors weights, fp16 below UHD / fp32 above. |
| FILM (ECCV'22) | Apache-2.0 (Google Research) | CUDA only (PyTorch TorchScript) | Large-motion feature-pyramid interpolator. Official `film_net_fp16.pt`: fp16 on GPU — measured 2.9 GiB peak at 1080p, 5.1 GiB at 1440p, 11.3 GiB at 4K. Automatically tiles (64-px tiles, feathered blend) when free VRAM is below the estimate or on CUDA OOM. Slowest per pair. |

**Artifact repair (used internally by the QA stage)**: SCUNet (Apache-2.0 arch,
personal-use weights) and deepDeband-f (BSD-3 + MIT archs, personal-use weights);
both auto-download on first use when AI repairs are enabled.

**Face restoration** (optional stage, uses YuNet detection + a restoration model)

| Model | License | Backend | Notes |
|---|---|---|---|
| CodeFormer (NeurIPS 2022) | **S-Lab License 1.0 — non-commercial ⚠️** | CUDA | Default. Official `codeformer.pth` (515/515 keys strict load). Fidelity knob w: 0 = maximum prior restoration, 1 = closest to input. |
| GFPGAN v1.4 | Apache-2.0 (Tencent ARC) | CUDA | StyleGAN2 clean generator, official `GFPGANv1.4.pth` (285/285 keys strict load). |
| YuNet (detector) | Apache-2.0 (OpenCV Zoo) | OpenCV DNN (CPU) | Face detection for alignment; bundled or fetched via the manifest. |

**Depth maps**: Limbo v1/v2 (**CC BY-NC 4.0 ⚠️**, anime finetunes), Depth-Anything
V2 Small and Depth-Anything-3 small/base (Apache-2.0).

## Output files

For an input `myvideo.mp4` you get, next to the original:

| File | What it is |
|---|---|
| `myvideo_enhanced.mp4` | The enhanced video (H.265 10-bit by default) with audio passthrough. A numeric suffix (`_enhanced_1`) avoids overwriting existing files. |
| `myvideo_report.json` / `.png` | Artifact report (machine-readable + image). |
| `myvideo_depth.mp4` or `myvideo_depth/` | Depth map output, only when depth generation is enabled. |
| `myvideo_3d.mp4` | 2D-to-3D stereoscopic output (SBS / Over-Under / anaglyph), only when stereoscopy is enabled. |

## SDR to HDR10 and audio enhancement

**SDR → HDR10** (Settings → Output → "Convert SDR to HDR10"): the final encode
converts SDR BT.709 video to HDR10 — PQ / BT.2020 with SDR white at 203 nits and
highlights expanded up to the chosen peak (600 / 1000 / 1500 / 2000 / 4000 nits).
This is algorithmic inverse tone mapping done by FFmpeg (`zscale` + `lutyuv`), the
same method FFmpeg Forge uses; there is no neural network in the loop (FFmpeg
Forge's only HDR "model" is NVIDIA RTX TrueHDR, which the ffmpeg builds on this
machine do not include). x265 writes the HDR10 static metadata (mastering display
+ MaxCLL/MaxFALL) and the stream is tagged bt2020 / smpte2084 / bt2020nc. Needs the
H.265 10-bit codec.

**Audio enhancement** (Settings → "Audio enhancement"): one FFmpeg filter pass on
the audio track before the final mux:

| Mode | What it does |
|---|---|
| Denoise (RNNoise neural) | `arnndn` with an RNNoise model (`rnnoise_sh` gentle, `rnnoise_mp` stronger) — removes steady hiss/background noise; `afftdn` (FFmpeg's own FFT denoiser) needs no model. |
| 48 kHz bandwidth upsampling | `aresample` to 48 kHz with soxr + a gentle air shelf above 12 kHz. |
| Denoise + 48 kHz | both of the above. |
| Loudness normalize | EBU R128 `loudnorm` to -16 LUFS (streaming target). |
| Separate stems + AudioSR → remix (stereo) | **Audio engine**: Demucs `htdemucs` separates vocals / drums / bass / other, AudioSR super-resolves every stem to 48 kHz, stems summed back to stereo. |
| Separate stems + AudioSR → multichannel (8ch 7.1) | **Audio engine**: same separation + AudioSR, stems written as channel pairs in 7.1 order (FL/FR vocals, FC/LFE drums, BL/BR bass, SL/SR other). |
| Overtone — 48 kHz stereo bandwidth extension | **Audio engine**: restores compressed or band-limited stereo audio (low-bitrate MP3/AAC/Vorbis/Opus, low-passed tracks) to full 48 kHz stereo in 2 flow-matching steps (cubic-compressed Mid/Side STFT, no neural vocoder). |

The stem-separation modes run in their own venv (`engines/venv_audio`, Python 3.11 with
torchaudio 2.10 and AudioSR's pinned numpy/transformers) — install once with
`python engines/setup_engines.py audio` (about 5 GB venv + 2 × 6.2 GB AudioSR
weights + 2 GB DeFormer checkpoints). **Separator** picks the stem separator:
Demucs `htdemucs` (4 stems) or **DeFormer** (`facebook/DeFormer`: 12 instrument
stems — drums, bass, vocals, piano, ac/e-guitar, wind, pitched percussion, keys,
sitar, sfx, strings — folded into the same vocals/drums/bass/other groups; the 12
individual stems are kept under `audio_enhanced_engine/stems/deformer/`).
DeFormer-M is the default DeFormer checkpoint; DeFormer-S is the smallest/fastest,
the two "paper" checkpoints are the models reported in the paper. **DeFormer
weights are CC-BY-NC 4.0 (non-commercial).** "AudioSR model" picks `basic`
(music / general), `speech` (voice only) or `none` (separate + 48 kHz resample
only); "Steps" is the AudioSR DDIM step count (25 fast … 200 slow; 50 default).
The separated stems are kept in the job store under `audio_enhanced_engine/stems/`.

**Overtone** (`mrfakename/overtone`, Apache-2.0, experimental) is a separate
audio engine with its own small venv: `python engines/setup_engines.py overtone`
(py3.12 + torch 2.10, ~100 MB checkpoints — 61.6 MB base / 37.4 MB small). It
restores the whole stereo track to 48 kHz bandwidth (codec / low-pass restoration),
not stems: `base` (30.8M params, best quality, default) or `small` (18.7M, faster),
and **Steps** 1 / 2 / 4 / 8 (2 = the model's default). It is the right choice for
a low-bitrate 22 kHz MP3 or a muffled recording where you want the highs back
without stem separation; output is always stereo 48 kHz (encoded to the job's
container like the other engine modes). Works on the Audio tab as well: pick
*Overtone — 48 kHz stereo bandwidth extension* in the Mode combo (Overtone variant
and Steps appear below).

"External audio file" replaces the video's own audio track with another file
(audio or video); with enhancement enabled that file is processed instead. Output
audio is AAC 256k in `.m4a` (MP4; 512k for the 8-channel mode) or FLAC (MKV),
stream-copied into the result.

## SDXL HiRes Fix (tiled img2img detail pass)

`sdxl_hires_x2` / `sdxl_hires_x4` add texture rather than structure: each frame is
upscaled (Lanczos) to x2/x4 and then passed through SDXL base 1.0 img2img tile by
tile at low denoise, the tiles feather-blended together. Use it as **Pass 2** (or
the only pass when the clip is already high resolution) after a real upscaler such
as SeedVR2 x4 / RelayVSR x4 — denoise 0.20–0.35 keeps the composition while adding
crisp micro-detail; higher values start changing content.

**How to run it**: tick **Enable SDXL HiRes Fix detail pass** in the *SDXL HiRes Fix*
group — it runs as an extra pass after Pass 1 / Pass 2 (or as the only pass when *Enable
AI upscaling* is off) — and pick its **Scale**: **1× (detail only)** keeps the resolution
for a pure detail pass after a real upscaler (e.g. Pass 1 = SeedVR2 x4, SDXL pass 1×), or
2× / 3× / 4× to also upscale (the engine does its own Lanczos upscale, then the tiled
img2img). The same models (`sdxl_hires_x2` / `sdxl_hires_x4`) can also be selected
directly in the Pass 1 / Pass 2 model combos, where the 1× scale entry is only enabled
for them.

Settings → **SDXL HiRes Fix**: prompt (default "high detail, crisp texture, sharp
focus, natural lighting, photographic"), negative prompt, denoise (0.30), steps
(25; effective steps = steps × denoise), CFG (5.0), tile (512 / 768 / 1024 px),
overlap (128 px) and seed. A 1024-px tile at denoise 0.30 takes roughly 1–2 s on a
32 GB card; a 1280x960 frame is 2–4 tiles. SD 3.5 Medium/Large are not included
because they are gated on Hugging Face (licence acceptance + token).

## Performance notes

- **First run per model/resolution builds a TensorRT engine** (tens of seconds to
  minutes); it's cached under `%LOCALAPPDATA%\ai-video-enhancer\models\engines\`
  and reused forever after (invalidated automatically on TRT/weights change).
- **VRAM is shared with everything else on your GPU.** If another process holds
  most of the VRAM, the app degrades gracefully: it skips doomed engine builds and
  falls back to PyTorch-CUDA, or runs upscalers in tiled mode. You'll see notices
  in the log — output quality is unaffected, speed may be.
- **Throughput ballpark** (RTX 5090, warm): RIFE ~24 ms/call @720p (~41 fps of
  interpolated frames), SR models ~10–13 ms/frame @360p input for the x2 anime
  lineup. A full 10-minute 1080p episode at 2× interpolation is roughly 5–8 minutes
  of GPU time end-to-end. See [docs/benchmarks.md](benchmarks.md) for measured tables.

## Troubleshooting

| Symptom | What it means / what to do |
|---|---|
| *No NVIDIA GPU detected* banner | The app needs a CUDA-capable NVIDIA GPU; nothing else runs without one. |
| *TensorRT engine build failed / skipped — using PyTorch-CUDA* in the log | Not an error: another process (e.g. a local LLM server) is holding most of the VRAM, so the app used its fallback path. Close the other GPU workload for full speed; no action needed otherwise. |
| *Out of memory* on a job | Lower the resolution target, use a smaller model (Cyte V1 / RIFE Lite), or free VRAM. The app fails the job with a clear message rather than corrupting output. |
| *ffmpeg not found* error when a job starts | Bundled builds ship FFmpeg in an `ffmpeg\` folder next to the exe — keep it together with `_internal\` if you move things around. Running from source: install a full build (`winget install Gyan.FFmpeg`) or drop `ffmpeg.exe` + `ffprobe.exe` into `tools\ffmpeg\`. |
| Model download failure | The downloader retries 3× with backoff and falls back to mirrors; persistent failures are usually network-side. Delete the partial file under `%LOCALAPPDATA%\ai-video-enhancer\models\` and retry. |
| *Disk full* mid-run | The job fails cleanly; nothing is left half-written in your output location and the temp workspace is cleared (it stays only if you enabled *Keep lossless workspace chunks*). |
| Job cancelled | Safe at any point — finished jobs are untouched. Re-queue the video to run it again. |
| Report shows many findings on a flat/texture-less clip | Known calibration note: very flat synthetic content (solid colors, in-place motion) can over-trigger temporal detectors. On real anime episodes the defaults are well calibrated; lower the sensitivity sliders if you want fewer flags. |

## Feedback loop (beta)

This is a beta build. If something misbehaves: note the **job's log lines**
(Processing page → live log, or `%LOCALAPPDATA%\ai-video-enhancer\logs\aive.log`, rotating 5 MB ×4), the
preset/model/resolution involved, and what you expected to happen — that's all
the information needed to reproduce it.
