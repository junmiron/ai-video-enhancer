# Handoff — AI Video Enhancer (for opencode / Hermes or any next agent)

**Date:** 2026-12-20 · **Repo:** `D:\Code\ai-video-enhancer` · **Branch:** `main` · **Latest commits:** `bdb0f60`, `dcf0283` (+ the launcher/bootstrapper pass)
**State in one line:** M0–M12 are code-complete on `main`; the unit suite is **412 passed, 1 failed** — the one failure is
the pre-existing `tests/test_depth_gpu.py::test_streaming_trt_vs_eager_acceptance` (fp16 streaming depth ONNX drifts
3.85 % against a 2 % bar under TRT 11). `dist/` is stale (built before M11/M12) and not E2E-verified.

---

## 1. What this app is

GUI-only (PySide6) video enhancer for personal use on an RTX 5090 (32 GB VRAM). Pipeline per
scene segment: [optional **widescreen**] → **frame interpolation** / **super-resolution** (order
user-selectable) → [optional **face restoration**] → **artifact QA/restore** → encode; optional
**depth-map / 2D-to-3D stereoscopy** post-pass. Output: H.265 main10 anime profile (x265, CRF 19 default).

Models (32 in `assets/models/manifest.json`):
- FI: RIFE 4.25 (Lite/Balanced/Heavy), GMFSS, M2M, AMT-S/L, EMA-VFI, FILM (official TorchScript).
- SR: ShuffleCUGAN x2, Fallin soft/strong, SPAN V2, Cyte V1, OpenProteus, Real-ESRGAN x4plus, HAT x4,
  SwinIR x4, VRT x4 / RVRT x4 / BasicVSR++ x4 (windowed clip models), SeedVR2-3B (diffusion clip).
- Restore: SCUNet, deepDeband-f. Depth: Limbo v1/v2, DAv2-small, DA3 small/base.
- Face: YuNet + CodeFormer (default, S-Lab NC ⚠️) / GFPGAN v1.4.

Hard user constraints (do not regress):
- GUI only; **no console windows** during normal operation (`console=False`; see `tests/test_no_console_windows.py`).
- Downloads must use `huggingface_hub.snapshot_download` / HF resolve URLs — never wget.
- H.265 10-bit anime output profile.
- Stage order is user-selectable: `fi_first` (default) or `sr_first`. The user's real-world config is
  **sr_first** with SeedVR x4 + GMFSS → 60 fps on a 320x240 source.
- Stages must never co-reside in VRAM (orchestrator `unload()` lifecycle + `FrameSpool`; QA included).

## 2. Environment facts (this machine)

| Fact | Detail |
|---|---|
| Python | `C:\Python314\python.exe` (torch 2.12+cu132, tensorrt 11.1 cu13, PySide6 6.11, opencv, scenedetect) |
| GPU | RTX 5090, 32 GB VRAM. **LM Studio usually occupies most of it** — the agent cannot run GPU E2E tests; the user frees VRAM and runs them (or an agent may only when the user confirms VRAM is free). |
| `nvidia-smi` | Per-process GPU memory attribution shows **N/A** on this system. Infer VRAM behavior from OOM messages / total usage, not the process table. |
| ffmpeg | WinGet install; nested-shell quoting in Git Bash breaks — prefer batch files or direct exe paths when scripting. |
| Test suite | `C:\Python314\python.exe -m pytest tests/ -q` → ~4–5 min, 1 known GPU failure (see top). GPU tests are marked `gpu` but not excluded by default. |
| Build | `C:\Python314\python.exe -m PyInstaller packaging\aive.spec --noconfirm` from repo root (~5–15 min) → `dist/ai-video-enhancer/ai-video-enhancer.exe` + `_internal/`. One-shot alternative: `powershell -ExecutionPolicy Bypass -File packaging\build.ps1`. See `packaging/BUILD.md`. |
| GitHub | Public repo, `gh` CLI authenticated as **junmiron** (https protocol). Push only when the user asks. |

## 3. What landed since the previous handoff (`141f92d`)

- **`e30024f`** — M11: transformer SR (HAT x4, SwinIR x4) and FI (EMA-VFI), widescreen expansion
  (3 modes), 2D-to-3D stereoscopy (DIBR; SBS / OU / anaglyph), GUI controls, docs (design-v2 / plan-v2 / specs).
- **`bdb0f60`** — face restoration stage (CodeFormer / GFPGAN v1.4 on vendored upstream archs, strict
  checkpoint loads), multi-pass SR staging, `inference_backend` plumbing (auto/tensorrt/cuda/onnx) for
  FI+SR, VRT / RVRT / BasicVSR++ sliding-window clip SR (`aive/core/temporal_windows.py`), FILM re-added
  on the official TorchScript checkpoint (fp16 on GPU, 4K ~11.3 GiB, VRAM-budgeted 64-px tiled fallback
  + CUDA-OOM retry), `FrameSpool` (replaces per-stage `list()`; last stage streams to the encoder),
  `QAStage.unload()` + `clear_restore_runner_cache()`, TRT ≥ 11 fp16 fix (no per-layer HALF forcing),
  12 WIP test failures fixed, manifest reduced to models with real implementations (32).
- **Launcher / first-run setup (v2 distribution)** — `packaging/launcher.py` + `launcher.spec` +
  `build_launcher.ps1`: one ~28 MB exe (`dist/launcher/ai-video-enhancer.exe`) that provisions
  `_internal\` next to itself on first run (bundled uv 0.13.7 → portable CPython 3.14 via
  `uv python install --no-bin` → `uv venv` → hash-pinned wheel set → `app.zip` → import verify) and
  starts the app with `--first-run`. GPU gate: `nvidia-smi` → `requirements-cu132.lock`
  (torch 2.12.1+cu132, torchvision, tensorrt 11.1) on driver r580+, **no NVIDIA GPU →
  `requirements-cpu.lock` with zero CUDA packages**, NVIDIA + old driver → DriverTooOld message
  (no silent CPU fallback). `--repair`, `--setup-only`, `--lock cpu|cu132`, `--runtime-dir`.
  App side: `aive/ui/model_chooser.py` (+ `model_chooser_model.py`) "Choose models to download"
  dialog (packs Animate/Live/Depth & 3D/Face, sizes from manifest `size_bytes` via
  `tools/fetch_model_sizes.py`, cached state, per-model progress), opened on `--first-run` or
  Settings → "Download / manage models…"; settings hides TensorRT/ONNX backends + shows a note
  when the worker reports no CUDA; face controls wired to `settings_changed` (were not).
  Verified end-to-end on this machine: CPU-lock setup (20 s) and CUDA-lock setup (~2 min, cuda=True,
  TensorRT 11.1) in scratch dirs, launcher stamp→launch path, offscreen smoke run from the venv.
- **Widescreen / stereo / Vulkan / docs pass** — widescreen Mode A rewritten (exact 1:1 centre plateau capped by geometry,
  ~33 % of width for 4:3→16:9 with a 4× edge cap; vectorised; `anamorphic_plan()` / `anamorphic_xmap()`),
  Mode C documented honestly (mirror outfill, no optical flow, `mirror_outfill_frame` + compat alias),
  anaglyph channel order fixed (`render_stereo_frame` takes RGB; `depth_pass.render_stereo_bgr()` converts
  from the BGR pipeline), Vulkan/NCNN backend removed (no installable binding honours `runner(img0, img1, t)`),
  manifest `vulkan` keys dropped + `onnx` only on SR frame models, docs refreshed (README, user-guide,
  licenses, specs §5/§6, design-v2, plan-v2), tests for all of the above.

## 4. Remaining work

### P1 — Builds / releases
- **Launcher (primary download)**: `powershell -ExecutionPolicy Bypass -File packaging\build_launcher.ps1`
  → `dist\launcher\ai-video-enhancer.exe` (~28 MB). Upload that single exe to Releases.
- **Offline bundle (alternative)**: `packaging\build.ps1` → `dist\ai-video-enhancer\` (rebuild after code changes).
- `dist\launcher\ai-video-enhancer.exe` on disk is current as of the launcher pass.
- Not automated yet: shipping app updates as a new `app.zip` swap into `_internal\app\`
  (currently an update = new launcher exe + `--repair`, or new offline bundle), and a
  Start-menu/Desktop shortcut (the exe itself is what users double-click).

### P2 — E2E test (needs free VRAM → user runs it, or agent only after explicit confirmation)
User's standard test: run the exe with **seedvr_anime x4 + gmfss 60 fps, sr_first** on `G:\AI\OPENING.AVI`
(320x240 @10 fps, 600 frames → 14 scene segments). Also worth a smoke run of: FILM on a short clip, face
restoration on a clip with faces, widescreen 4:3→16:9, and stereo anaglyph output.

### P3 — Open review items (not done yet)
- **Depth fp16 drift** — `tests/test_depth_gpu.py::test_streaming_trt_vs_eager_acceptance`: fp16 streaming ONNX
  drifts 3.85 % vs 2 % bar (reproduced with and without the TRT fp16-flag fix; the fp16 graph itself quantises
  it). Widen the fp32 blocklist (the earlier attempt hit an onnxruntime SSA error in `to_fp16`) or export fp32
  for these depth models.
- **#10 — GPU test markers / `addopts`** — GPU tests currently run in the default suite (and the depth GPU test
  fails on the suite); consider `-m "not gpu"` in addopts plus clear docs.
- **#16 — multi-pass SR UX polish** — Pass 2 selector exists in Settings; check validation/labels for
  incompatible combos (e.g. Pass 2 = clip model after a frame model) and surface it in the report/log.

### P4 — Optional polish (only if user asks)
- Push to GitHub (`gh` as junmiron) and refresh the release ZIP via `packaging/make_release_zip.ps1`.
- `tools/bench_all.py` numbers for the new models (HAT, SwinIR, VRT/RVRT/BasicVSR++, EMA-VFI, FILM, CodeFormer).

## 5. Key files map

| Path | Role |
|---|---|
| `aive/core/orchestrator.py` | Pipeline orchestrator: per-segment loop, stage chain (`build_stage_chain`), `finished` lifecycle, `_release_stages`, `FrameSpool` handoff, progress events |
| `aive/core/frame_spool.py` | Raw HWC-uint8 temp-file spool between stages (bounded RAM) |
| `aive/core/temporal_windows.py` | `iter_windowed_inference` — linear-overlap windowed clip inference |
| `aive/ui/worker.py` | Worker process (runs pipeline off the GUI thread); job queue + control token |
| `aive/ui/pages/settings_page.py` | All settings UI (upscale pass 1/2, FI, QA, widescreen, face, depth/3D, output, backend) |
| `aive/stages/interpolate/stage.py` | InterpolateStage + RIFERunner (+ gap plan / dedup); `build_fi_runner` routing |
| `aive/stages/interpolate/film_model.py` | FILMRunner — official TorchScript checkpoint, fp16, VRAM-budgeted tiling |
| `aive/stages/interpolate/{gmfss,m2m,amt,ema_vfi}_model.py` | Torch-CUDA FI runners |
| `aive/stages/upscale/stage.py` | UpscaleStage + SRRunner (TRT full-frame/tiled; cascade passes; windowed clip SR) |
| `aive/stages/upscale/_seedvr/runner.py` | SeedVrRunner: temporal clip SR, windowed inference w/ overlap blend, OOM→half-window retry |
| `aive/stages/upscale/tiling.py` | SR/FILM spatial tiling helpers (plan_tiles, feather_mask, blend_into) |
| `aive/stages/face/` | YuNet aligner + CodeFormer/GFPGAN wrappers (`_upstream/` vendored archs) |
| `aive/stages/widescreen/stage.py` | Widescreen expansion: anamorphic (plan/xmap/expand), ambient fill, mirror outfill |
| `aive/stages/depth/{depth_pass,stereo3d,writer}.py` | Depth pass + DIBR stereoscopy writers (`render_stereo_bgr` is the RGB/BGR boundary) |
| `aive/inference/trt.py` | TensorRT engine build + TrtRunner (`infer`, `infer_multi`, `unload`) |
| `aive/inference/backend.py` | TorchRunner + ONNXRunner (no Vulkan runner — see docstring) |
| `aive/models/{registry,downloader}.py` | Model registry + HF downloads w/ sha256 verify & resume |
| `assets/models/manifest.json` | All 32 models: URLs, hashes, min VRAM, backends, licenses, notes |
| `packaging/launcher.py` | Launcher/setup: GPU gate, uv-based provisioning of `_internal\`, Tk setup window, `--repair/--setup-only/--lock/--runtime-dir` |
| `packaging/launcher.spec`, `packaging/build_launcher.ps1`, `packaging/make_app_zip.py` | Launcher build: embeds uv.exe + app.zip + `requirements-cu132.lock` / `requirements-cpu.lock` (compiled from `requirements*.in` + overrides) |
| `aive/ui/model_chooser.py`, `aive/ui/model_chooser_model.py` | "Choose models to download" dialog (first run / Settings); pure logic split out for tests |
| `tools/fetch_model_sizes.py` | Fills manifest `size_bytes` via HEAD requests (re-run after manifest changes) |
| `packaging/aive.spec`, `packaging/BUILD.md`, `packaging/build.ps1` | Offline PyInstaller onedir bundle spec + build docs/scripts |
| `docs/design.md`, `docs/plan.md`, `docs/design-v2.md`, `docs/plan-v2.md`, `docs/specs.md` | Design, milestone plan, M11/M12 specs + remediation log |
| `docs/user-guide.md`, `docs/licenses.md`, `docs/seedvr2.md`, `docs/benchmarks.md` | User guide, license audit, SeedVR deep-dive, benchmarks |

## 6. Known open items / non-goals (do not re-litigate without the user)
- **FILM is in the product again** (user decision: "keep FILM but make sure it could work on 32gb of vram").
  It runs the official TorchScript checkpoint on CUDA/fp16 (no TensorRT). Note: `torch.jit.load` emits a
  Python-3.14 deprecation warning; if a future torch build drops it, FILM needs a `torch.export`/state-dict variant.
- **Distribution = launcher exe + `_internal\` created at first run** (user decision, Dec 2026). The
  PyInstaller onedir bundle is the offline alternative only. The launcher exe must stay next to
  `_internal\`; `--repair` rebuilds it. CPU wheel set has no CUDA packages and the app has no
  working CPU inference path (UI/QA only) — do not "fix" that by installing CUDA on a CPU lock.
- **No Vulkan backend.** Removed; do not re-add without a binding that accepts an arbitrary timestep.
- **Widescreen Mode A** cannot keep 60 % of the width 1:1 for 4:3→16:9 — geometry caps the plateau at ~33 %
  with the 4× edge-stretch cap. The UI/logs state the effective percentage.
- **Widescreen Mode C** (`generative_outpaint` id) is a mirror reflection, not generative outpainting, and has
  no optical-flow temporal propagation.
- **CodeFormer weights are S-Lab License 1.0 (non-commercial ⚠️)** — flagged in the UI/manifest/licenses.md.
- SeedVR: one-step inference (CFG 1.0, 1 step) per upstream defaults; wavelet color-fix keeps source colors;
  cannot be used for depth post-upscale (per-frame path only).
- Checkpoint resume is keyed on input file + content-affecting settings fingerprint; stale chunks discarded.

## 7. Commands cheat-sheet
```powershell
# compile check (fast)
C:\Python314\python.exe -m py_compile aive/core/orchestrator.py aive/inference/trt.py aive/stages/upscale/stage.py aive/stages/interpolate/stage.py

# full test suite (~4–5 min)
cd D:\Code\ai-video-enhancer && C:\Python314\python.exe -m pytest tests/ -q

# targeted suites used during the Dec 2026 pass
C:\Python314\python.exe -m pytest tests/test_widescreen.py tests/test_stereo3d.py tests/test_modern_models.py tests/test_interpolate_stage.py tests/test_face_restoration.py tests/test_frame_spool.py tests/test_temporal_windows.py tests/test_video_restoration_models.py -q

# rebuild bundle (5–15 min)
C:\Python314\python.exe -m PyInstaller packaging\aive.spec --noconfirm

# run the app (user's test target)
D:\Code\ai-video-enhancer\dist\ai-video-enhancer\ai-video-enhancer.exe
```
