# AI Video Enhancer

A desktop app that upscales video with state-of-the-art AI models, adds frame
interpolation, and then **automatically detects artifacts introduced by the
upscale/interpolation and repairs them** — with a friendly UI and a transparent
artifact report. Personal-use Windows app for NVIDIA GPUs (CUDA + TensorRT).

## Status: v1 beta — M0–M12 code-complete (412 unit tests passing; 1 known GPU depth test failing, see [HANDOFF.md](<HANDOFF.md>))

| Document | Purpose |
|---|---|
| [docs/user-guide.md](<docs/user-guide.md>) | **Start here** — presets, settings, reading the artifact report, models & licenses, troubleshooting |
| [docs/design.md](<docs/design.md>) | Product design, architecture, model selection, artifact system, UI/UX |
| [docs/plan.md](<docs/plan.md>) | Phased implementation plan with milestones and acceptance criteria (progress log at the bottom) |
| [docs/design-v2.md](<docs/design-v2.md>) · [docs/plan-v2.md](<docs/plan-v2.md>) · [docs/specs.md](<docs/specs.md>) | M11/M12 capabilities: modern transformer SR/FI models, widescreen expansion, 2D-to-3D stereoscopy, face restoration, inference backends (specs carry the measured numbers) |
| [HANDOFF.md](<HANDOFF.md>) | State for the next contributor: environment facts, hard constraints, what is verified vs pending |
| [docs/licenses.md](<docs/licenses.md>) | License audit: per-model weight/arch tables + verification dates |
| [docs/seedvr2.md](<docs/seedvr2.md>) | SeedVR2 diffusion video upscaler — how it works and its current status (experimental) |
| [docs/benchmarks.md](<docs/benchmarks.md>) | Measured throughput tables (auto-updated snapshot + per-milestone findings); re-run with `python tools/bench_all.py` |
| [packaging/BUILD.md](<packaging/BUILD.md>) | How to build the Windows package, installer and release ZIP (`powershell -File packaging\build.ps1`) |

## One-paragraph pitch

Drop in a video → pick a preset (Anime / Live Action / Mixed / Fast Preview) →
the app runs **AI upscale → frame interpolation → artifact detection & repair**
using current open models, then hands back a clean H.265 10-bit file plus a
report showing what artifacts were found and fixed — with an optional depth-map
output on top.

## What's in the box (v1)

- **Upscale**: ShuffleCUGAN x2, Fallin soft/strong, SPAN V2, Cyte V1, OpenProteus
  Compact i2 (anime), Real-ESRGAN x4plus (live action), NERVE x2/x4 (fast norm-free
  CNN), HAT x4, SwinIR x4 and the DAT x4 family (DAT / DAT-2 / DAT-S / DAT-light,
  transformer; DAT & DAT-2 run fp32 because their fp16 graph overflows) —
  TensorRT fp16 with PyTorch-CUDA fallback, automatic tiled mode
  as a VRAM safety valve. Integer-power targets beyond a model's native scale
  (e.g. ×4 on an ×2 model) are reached by **cascading AI passes** — no plain
  resampling in between; a **second configurable pass** (model + scale) is
  selectable in Settings, and passes spool to disk + unload between stages so
  they never co-reside in VRAM.
- **Heavy diffusion video-SR engines** (own venvs under `engines/`, set up with
  `python engines/setup_engines.py`): **RelayVSR x4** ("RazorNext"), **VOSR 2.0
  x2** ("VisionNext"), **Kandinsky-6-SR x2/x4**, **Kandinsky ImageSR 2.0 Flash
  x2/x4** (one-step per-frame), **LTX-2.5 x2** (Refine Details IC-LoRA) through WanGP and **SDXL HiRes Fix
  x2/x4** (tiled SDXL img2img detail pass at low denoise) —
  each runs as a child process in its own Python/torch/diffusers generation and
  streams frames to the app, so the model loads once per job.
- **Temporal video-restoration SR** (clip models, CUDA): VRT x4, RVRT x4,
  BasicVSR++ x4 and RealBasicVSR x4 run windowed over the clip (linear overlap crossfade, 64-px
  aligned padding) — bounded memory, no per-clip full-length buffering.
- **Experimental diffusion video upscaler**: SeedVR2-3B (ByteDance, Apache-2.0) —
  a one-step diffusion restoration transformer that runs the whole temporal clip
  through a Video-VAE + NaDiT denoise with wavelet color-fix blending onto the
  input frames. CUDA-only (no TensorRT path); ~14 GB weights across 4 files,
  ≥12 GiB free VRAM. See [docs/seedvr2.md](<docs/seedvr2.md>).
- **Frame interpolation**: RIFE 4.25 family (Lite/Balanced/Heavy), GMFSS, M2M,
  AMT-S / AMT-L (CVPR'23), EMA-VFI and **FILM** (ECCV'22, official TorchScript
  checkpoint: fp16 on GPU, 4K peak ~11.3 GiB, automatic 64-px tiled fallback when
  free VRAM is short) — scene-cut protection, de-duplication of held frames, any
  multiplier (target-FPS or fixed ×).
- **Face restoration** (optional; classic per-frame or temporal-stable workflow — pre-clean, anchor blend, temporal smooth): YuNet detection + FFHQ alignment, then
  **CodeFormer** (default, S-Lab licence ⚠️) or **GFPGAN v1.4** — restoration
  strength slider (1.0 = full model output), official checkpoints loaded strictly.
- **Audio**: RNNoise denoise, 48 kHz upsampling, loudness normalisation, **Demucs / DeFormer**
  12-stem separation (slot-wise decoder patch keeps VRAM < 15 GB), **AudioSR** 48 kHz
  super-resolution with Demucs/DeFormer stems, and **Overtone** 48 kHz stereo bandwidth
  extension / codec restoration (mp3/wav/flac → m4a/flac/wav/mp3).
- **AI image edit** (Image tab, one *Model* selector): **Ideogram 4.6 dev** (gated HF weights,
  non-commercial, 9.3B flow-matching DiT, 12 steps), **Qwen-Image-Edit-2511** (Apache-2.0,
  20B MMDiT + Qwen2.5-VL-7B, 40 steps, true CFG 4.0, 4-bit NF4 transformer, components offloaded
  one at a time) or **Qwen-Image-Edit-2511 — Multiple Angles LoRA** (the same model + the fal camera-view
  LoRA: 96 poses from Azimuth / Elevation / Distance combos + LoRA strength) — prompt-driven edit
  before widescreen/upscale/face, with a before/after preview on the Preview page; plus the
  Ideogram Outpaint LoRA for image widescreen expansion.
- **Home workspace** with Video / Audio / Image tabs: drop a file and set the options
  right below it — each tab shows the Advanced options for that media type (the Video
  tab the whole page minus About, the Image tab only the image groups, the Audio tab a
  compact panel where only the selected mode's options stay enabled), with the presets
  in a combo instead of template cards — or let *Analyze & suggest* read the file
  (resolution, fps, bitrate, audio, sampled-frame noise) and your GPU VRAM and propose
  improvements; the same settings stay in **Advanced**. Audio-only jobs (mp3 / wav / flac → denoised 48 kHz
  m4a / flac / wav / mp3) and single-image jobs (PNG / JPEG / WebP via the frame
  models, SDXL HiRes Fix, face restoration, QA).
- **Optimized end-to-end flow** (preset + *Temporal stability* group): pre-clean
  `hqdn3d` at decode, temporally aware SeedVR2 x2 single pass, Lanczos anchor blend,
  interpolation after the upscale, FFmpeg deflicker + film grain on the final
  encode — every piece is also available on its own.
- **Widescreen expansion** (4:3 / 1:1 / vertical → 16:9 or 21:9): smart anamorphic
  (exact 1:1 centre plateau, geometry-capped, smooth edge stretch), ambient
  outfill (blurred dimmed wings), mirror outfill (reflected wings, feathered seam) or
  generative outpainting with LTX-2.5 22B + the In-Outpainting IC-LoRA through WanGP
  (~22.5 GiB VRAM at 1280x704 on a 32 GB card) — and, for single images, Ideogram 4.6 +
  the Outpaint LoRA (`ausboss/Ideogram-4.6-Dev-Outpaint-LoRA`).
- **2D-to-3D stereoscopy** (with the depth pass): DIBR left/right views →
  Half/Full SBS, Half/Full Over-Under or Red-Cyan anaglyph (Dubois / half-colour),
  adjustable separation and convergence, Telea/edge-fill disocclusion inpainting.
- **SDR → HDR10** (optional): algorithmic inverse tone mapping at the final encode
  (FFmpeg `zscale` + `lutyuv`, the FFmpeg Forge method — no neural network),
  peak 600–4000 nits, x265 HDR10 mastering-display + MaxCLL metadata.
- **Audio enhancement** (optional): RNNoise neural denoise (FFmpeg `arnndn`) or
  `afftdn`, 48 kHz soxr upsampling + air shelf, EBU R128 loudness — applied to the
  video's own track or an external audio file. Plus the **audio engine** (own venv
  `engines/venv_audio`, `python engines/setup_engines.py audio`): **Demucs** (or
  **DeFormer**, 12 instrument stems, CC-BY-NC weights) splits the audio into
  vocals / drums / bass / other, **AudioSR** super-resolves every
  stem to 48 kHz, then the stems are summed back to stereo or written as an
  8-channel 7.1 multichannel track (one channel pair per stem).
- **Artifact QA** (the differentiator): detects flicker, ghosting, banding,
  halo/ringing, line-art drift, color drift and regression frames after the AI
  stages; applies targeted repairs (incl. SCUNet + deepDeband-f AI models),
  re-measures to verify each fix, and writes a JSON/PNG report.
- **Depth maps** (optional post-pass): Limbo v1/v2 (anime streaming),
  Depth-Anything V2 Small, experimental Depth-Anything-3 small/base → 10-bit
  grayscale MP4 or lossless PNG sequence, or 3D stereoscopy output.
- **Inference backends**: Auto (TensorRT → PyTorch-CUDA), TensorRT, PyTorch-CUDA,
  and ONNX Runtime for super-resolution frame models only. No Vulkan backend.
- **UI**: PySide6 dark theme — queue + presets, per-stage progress with VRAM/RAM
  meters and live log, before/after preview with artifact markers, report view.

## Get it

### Option 1 — Windows launcher (recommended, small download)

Download `ai-video-enhancer-0.2.0-win-x64.exe` from
[Releases](https://github.com/junmiron/ai-video-enhancer/releases) and keep it in a
folder (e.g. `D:\Apps\ai-video-enhancer\`). Double-click it.

- **First run** opens a setup window that creates `_internal\` next to the exe:
  portable Python (via bundled uv), the pinned wheel set chosen from an `nvidia-smi`
  probe — torch 2.12.1+cu132 + TensorRT 11.1 on an NVIDIA GPU with driver r580+, or a
  **CPU-only set with no CUDA/TensorRT packages at all** when there is no NVIDIA GPU —
  plus the app source. This downloads several GB once.
- The app then starts with the **“Choose models to download”** dialog (packs for Anime,
  Live action, Depth & 3D, Face; sizes and licences shown). *Skip for now* is fine —
  models download on first use — and the dialog is re-openable from
  Settings → *Download / manage models…*.
- **Later runs** start the app straight away. App updates only replace `_internal\app\`.
- Keep `ai-video-enhancer.exe` and `_internal\` together (move the folder as a unit).
  `ai-video-enhancer.exe --repair` rebuilds a broken runtime.
- An NVIDIA GPU with an older driver gets a driver-update message (it never silently
  installs CPU PyTorch on an NVIDIA machine). Without CUDA the app is UI/QA-only and
  hides the TensorRT/ONNX backends.

Requirements: Windows 10/11 x64, internet on first run, an NVIDIA GPU with a current
driver for the AI stages. Models are cached in
`%LOCALAPPDATA%\ai-video-enhancer\models\`; FFmpeg is taken from PATH or `tools\ffmpeg\`.

### Option 2 — Linux AppImage (recommended, small download)

Download `ai-video-enhancer-0.2.0-linux-x86_64.AppImage` from
[Releases](https://github.com/junmiron/ai-video-enhancer/releases), make it executable and run it:

```bash
chmod +x ai-video-enhancer-0.2.0-linux-x86_64.AppImage
./ai-video-enhancer-0.2.0-linux-x86_64.AppImage
```

- The AppImage is one ~38 MB file (it needs FUSE; without `libfuse2` run it as
  `APPIMAGE_EXTRACT_AND_RUN=1 ./ai-video-enhancer-0.2.0-linux-x86_64.AppImage`).
  **First run** provisions the same runtime as the Windows launcher into
  `~/.local/share/ai-video-enhancer/_internal` (portable Python 3.14 via uv, the pinned wheel set
  chosen from an `nvidia-smi` probe — torch 2.12.1+cu132 + TensorRT 11.1 on an NVIDIA GPU with
  driver r580+, or the CPU-only set with no CUDA/TensorRT packages when there is no NVIDIA GPU —
  and the app source), then starts the app with the **“Choose models to download”** dialog.
- **Later runs** start the app directly. A newer AppImage refreshes only
  `~/.local/share/ai-video-enhancer/_internal/app` (wheels and models stay).
  `./ai-video-enhancer-0.2.0-linux-x86_64.AppImage --repair` rebuilds a broken runtime;
  `--setup-only`, `--no-launch`, `--lock cpu|cu132`, `--runtime-dir <dir>` work as on Windows.
- Requirements: x86_64 Linux, internet on first run, **FFmpeg on PATH**
  (`sudo apt install ffmpeg` / `sudo pacman -S ffmpeg`), an NVIDIA GPU with driver r580+ for the
  AI stages (CUDA comes from the PyTorch wheels — no system CUDA toolkit needed). Models are
  cached in `~/.local/share/ai-video-enhancer/models/`; GPU engines
  (`python engines/setup_engines.py …`, run from `_internal/app/engines` or the repo) install
  their own Linux venvs under `~/.local/share/ai-video-enhancer/engines/`.
- The Linux build is x86_64 (glibc) only.

### Option 3 — offline bundle (Windows, no internet after download)

The classic PyInstaller bundle is still published as
`ai-video-enhancer-<ver>-win-x64.zip` **split parts** (GitHub caps assets at 2 GB; the
bundle is ~6 GB). Reassemble once, then extract the whole folder — `ai-video-enhancer.exe`
alone does not run:

```bat
:: Windows cmd (adjust part count to what you downloaded)
copy /b ai-video-enhancer-0.1.0-win-x64.zip.part01 + ^
        ai-video-enhancer-0.1.0-win-x64.zip.part02 + ^
        ai-video-enhancer-0.1.0-win-x64.zip.part03 = ai-video-enhancer-0.1.0-win-x64.zip

:: then extract (built-in tar, or right-click -> Extract All)
tar -xf ai-video-enhancer-0.1.0-win-x64.zip
```

Run `ai-video-enhancer\ai-video-enhancer.exe`. FFmpeg is bundled inside the folder; model
weights download on first use.

### Option 4 — build from source

Prerequisites:

- Windows 10/11 x64, NVIDIA GPU with a current driver (CUDA)
- Python 3.11–3.14 (3.14 verified): `winget install Python.Python.3.14` or python.org
- FFmpeg full build: `winget install Gyan.FFmpeg` — or drop `ffmpeg.exe` +
  `ffprobe.exe` into `tools\ffmpeg\` in the repo

```powershell
git clone https://github.com/junmiron/ai-video-enhancer.git
cd ai-video-enhancer

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .                 # numpy, opencv, torch (CUDA), tensorrt, PySide6, ...
# optional: pip install -e ".[speed]"   # xformers (depth speed-up) + onnxruntime

python run_gui.py                # run from source (python run_gui.py --first-run opens the model chooser)
```

Build the launcher (small single exe), the offline bundle (~5.9 GB) or the Linux AppImage:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_launcher.ps1   # -> dist\launcher\ai-video-enhancer.exe
powershell -ExecutionPolicy Bypass -File packaging\build.ps1            # -> dist\ai-video-enhancer\ (offline)
```

```bash
# inside WSL or a Linux box (python3 3.14 with tkinter, network)
bash packaging/build_appimage.sh    # -> dist/ai-video-enhancer-<ver>-linux-x86_64.AppImage
```

See [packaging/BUILD.md](<packaging/BUILD.md>) for the lock files, runtime layout and
release packaging.

Model weights download on first use (cached under
`%LOCALAPPDATA%\ai-video-enhancer\models\`). No video handy? Use *Generate
sample clip* on the Home page.

## Reference tools studied

| Tool | What we take from it |
|---|---|
| [TheAnimeScripter](https://github.com/NevermindNilas/TheAnimeScripter) (TAS) | Model lineup + hosts, depth-map streaming pattern, x265 anime encode tuning, QA mindset |
| [Video2X](https://github.com/k4yt3x/video2x) v6.x | Model lineup cross-check (Real-CUGAN, Real-ESRGAN, RIFE), standard test clip for benchmarks |
| [Flowframes](https://github.com/n00mkrad/flowframes) | Interpolation UX: scene-cut protection, frame de-duplication (anime), UHD mode, audio/metadata preservation |
| [VapourSynth ecosystem](https://www.vapoursynth.com/) | Feature ideas: scriptable chains, Deband-style filters; possible future "export as .py script" for power users |

## Key differentiator

No existing tool automatically measures what went wrong after AI upscale +
interpolation (flicker, ghosting, banding, halos, color drift) and applies
**targeted** fixes — then verifies the fix worked. That QA-and-repair stage is
the core of this project.
