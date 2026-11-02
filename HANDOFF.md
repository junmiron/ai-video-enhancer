# Handoff — AI Video Enhancer (for opencode / Hermes or any next agent)

**Date:** 2026-11-02 · **Repo:** `D:\Code\ai-video-enhancer` · **Branch:** `main` · **Latest commit:** `141f92d`
**State in one line:** Fix #4 (stage VRAM lifecycle) is **code-complete and unit-tested green**, but the
PyInstaller bundle in `dist/` was built from an OLDER commit and has NOT been E2E-verified on GPU.
The next agent's job is: rebuild → user E2E test with free VRAM → verify no stage co-residency → done.

---

## 1. What this app is

GUI-only (PySide6) video enhancer for personal use on an RTX 5090 (32 GB VRAM). Pipeline per
scene segment: **frame interpolation** (RIFE-425 variants, GMFSS, M2M, AMT-S/L) → **super-resolution**
(RealESRGAN-x4plus, ShuffleCUGAN x2, SCUNet, Spanimation V2, and SeedVR2-3B temporal clip SR) →
**artifact QA/restore** (flicker/ghosting/banding/halo/lineart/color-drift/regression detection + AI repairs),
optional **depth-map pass**. Output: H.265 main10 anime profile (x265, CRF 19 default).

Hard user constraints (do not regress):
- GUI only; **no console windows** during normal operation (`console=False`; see `tests/test_no_console_windows.py`).
- Downloads must use `huggingface_hub.snapshot_download` / HF resolve URLs — never wget.
- H.265 10-bit anime output profile.
- Stage order is user-selectable: `fi_first` (default) or `sr_first`. The user's real-world config is
  **sr_first** with SeedVR x4 + GMFSS → 60 fps on a 320x240 source.

## 2. Environment facts (this machine)

| Fact | Detail |
|---|---|
| Python | `C:\Python314\python.exe` (torch 2.12+cu132, tensorrt 11.1 cu13, PySide6 6.11, opencv, scenedetect) |
| GPU | RTX 5090, 32 GB VRAM. **LM Studio usually occupies most of it** — the Bionic agent cannot run GPU E2E tests; the user frees VRAM and runs them (or an agent may only when the user confirms VRAM is free). |
| `nvidia-smi` | Per-process GPU memory attribution shows **N/A** on this system. Infer VRAM behavior from OOM messages / total usage, not the process table. |
| ffmpeg | WinGet install; nested-shell quoting in Git Bash breaks — prefer batch files or direct exe paths when scripting. |
| Test suite | `C:\Python314\python.exe -m pytest tests/ -q` → ~70–95 s, no GPU needed for most, 1 skip expected. Was fully green at commit `141f92d`. |
| Build | `C:\Python314\python.exe -m PyInstaller packaging\aive.spec --noconfirm` from repo root (~5–15 min) → `dist/ai-video-enhancer/ai-video-enhancer.exe` + `_internal/`. One-shot alternative: `powershell -ExecutionPolicy Bypass -File packaging\build.ps1`. See `packaging/BUILD.md`. |
| GitHub | Public repo, `gh` CLI authenticated as **junmiron** (https protocol). Push only when the user asks. |

## 3. What was done in the last session (commit `141f92d`)

### Fix #4 — stages must never co-reside in VRAM
Root cause of the user's "used all 32 GB + PC RAM for hours" runs: consecutive pipeline stages kept
their GPU models resident simultaneously (e.g. SeedVR DiT ~6 GiB + VAE **and** GMFSS at once).

Implemented in `aive/core/orchestrator.py` (`run_pipeline`, per-segment loop):
- Each stage now runs **eagerly** within its iteration: `stream = list(_counting_frames(st.process(...)))`.
  (Previously the chain was lazy nested generators, so all stages' models were alive while encoding.)
- A module-level `finished` variable tracks the last fully-consumed stage and **persists across
  segments**: at every stage transition — including each segment boundary — the finished stage's GPU
  model is released (`st.unload()` + `_empty_cuda_cache()`) before the next stage loads.
- Identity skip: if `finished is st` (single-stage chain, same object reused), no release happens, so a
  single-model pipeline keeps its runner resident across segments (avoids ~20 s SeedVR reload per segment).
- Job end / cancel / error paths all call `_release_stages(stages)` so VRAM isn't held by the worker
  process across jobs.

Supporting cleanup methods (all guarded "cleanup must never fail a job"):
| Class | Method | File |
|---|---|---|
| `Stage` (base) | `unload()` no-op | `aive/core/orchestrator.py` |
| `InterpolateStage` | `unload()` → runner `.unload()`, clears `_runner`/`_runner_dims` | `aive/stages/interpolate/stage.py` |
| `RIFERunner` / `GMFSSRunner` / `M2MRunner` / `AMTRunner` | `unload()` (model→CPU, drop pair caches) | `aive/stages/interpolate/*.py` |
| `SRRunner` | `unload()` (TrtRunner engine + torch model) | `aive/stages/upscale/stage.py` |
| `UpscaleStage` | `unload()` (pops `_runners` and `_clip_runners`, calls each `.unload()`) | `aive/stages/upscale/stage.py` |
| `SeedVrRunner` | `unload()` | `aive/stages/upscale/_seedvr/runner.py` |
| `TrtRunner` | `unload()` (engine/context → None) + restored `infer()` | `aive/inference/trt.py` |

### Six bugs found & fixed in the WIP state (so nobody "re-fixes" them)
1. **`trt.py` syntax error** — a previous edit replaced `def infer(...)` with `def unload(self)` but left
   `infer`'s body inside `unload` (dangling `if`, undefined `x_nchw_f32`). File didn't even import;
   depth stage calls `.infer()`. Fixed: restored `infer()`, clean `unload()`.
2. **`orchestrator.py` NameError** — per-segment loop referenced an undefined `prev_st` (would crash every
   job on segment 1). Replaced with the `finished` design above.
3. **Cross-segment co-residency gap** — `finished` was originally declared *inside* the segment loop, so a
   new segment's first stage would start while the previous segment's last model was still resident.
   Fixed by declaring it before the segment loop.
4–6. **`hasattr(x, "unroll")` / `.unroll()` typos** in `InterpolateStage`, `SRRunner.unload()`, and
   `UpscaleStage.unload()` — they checked/called a nonexistent method name (runners define `unload()`), so
   release was a **silent no-op** (worst case: SeedVR never released). All fixed to `unload`;
   `InterpolateStage.unroll` renamed to `unload` (no external callers existed).

### Other changes in the same commit
- `settings_page.py`: FI model combo is now authoritative; RIFE quality remap only applies when a RIFE
  base model is selected (fixes user report "selected gmfss, log shows m2m").
- `manifest.json` + `aive.spec`: SeedVR2-3B (`seedvr_anime`) entry with 4 HF files/sha256; vendor source
  shipped as data + hiddenimports (`diffusers.*`, `rotary_embedding_torch`, `einops`, `tqdm`).
- `tests/test_worker_protocol.py::test_cancel_mid_run`: assertion updated — with eager execution the first
  `stage_progress` event may come from any chain stage (e.g. `"qa"`), not necessarily `"process"`.

## 4. Remaining work (in order)

### P1 — Rebuild the bundle (no VRAM needed, ~5–15 min CPU time)
```powershell
cd D:\Code\ai-video-enhancer
C:\Python314\python.exe -m PyInstaller packaging\aive.spec --noconfirm
```
Result: `dist/ai-video-enhancer/ai-video-enhancer.exe`. The bundle currently on disk is STALE (pre-Fix #4).

### P2 — E2E test (needs free VRAM → user runs it, or agent only after explicit confirmation)
User's standard test: run the exe with **seedvr_anime x4 + gmfss 60 fps, sr_first** on `G:\AI\OPENING.AVI`
(320x240 @10 fps, 600 frames → 14 scene segments).

### P3 — Verify the fix in the logs (checklist)
For each segment you should see this ordering (sr_first):
```
Segment N/14 ...
Upscaling: seedvr_anime ...            <- SeedVR loads FIRST for the segment
SeedVR runner ready (...)
Interpolation: gmfss @ 320x240 ...     <- GMFSS loads only AFTER upscale finished + was released
GMFSS runner ready (...)
Segment N+1/14 ...                     <- at boundary, GMFSS is released before SeedVR reloads
```
Expected & acceptable (by design): **SeedVR reloads per segment** (~20 s load + ~3 s VAE each; 14 segments ≈
5 min overhead). If the user complains about speed, that's the documented trade-off of never co-residing —
the alternative (two-pass architecture with intermediate chunks) is out of scope.

VRAM sanity: total GPU usage should stay well under 32 GB at all times; no "out of memory" / PC-RAM swap.
(`nvidia-smi` per-process column shows N/A on this box — use totals/OOM messages.)

### P4 — Optional polish (only if user asks)
- Docs: mention the per-segment SeedVR reload cost + unload lifecycle in `docs/user-guide.md` / `docs/seedvr2.md`.
- Push to GitHub (`gh` as junmiron) and refresh the release ZIP via `packaging/make_release_zip.ps1` — only on request.

## 5. Key files map

| Path | Role |
|---|---|
| `aive/core/orchestrator.py` | Pipeline orchestrator: per-segment loop, `finished` lifecycle, `_release_stages`, checkpointing, progress events |
| `aive/ui/worker.py` | Worker process (runs pipeline off the GUI thread); job queue + control token |
| `aive/stages/interpolate/stage.py` | InterpolateStage + RIFERunner (+ gap plan / dedup) |
| `aive/stages/interpolate/{gmfss,m2m,amt}_model.py` | Torch-CUDA FI runners (fixed-resolution, per-pair reuse cache) |
| `aive/stages/upscale/stage.py` | UpscaleStage + SRRunner (TRT full-frame/tiled; cascade passes for true Nx) |
| `aive/stages/upscale/_seedvr/runner.py` | SeedVrRunner: temporal clip SR, windowed inference w/ overlap blend, OOM→half-window retry |
| `aive/inference/trt.py` | TensorRT engine build (fp16→default fallback) + TrtRunner (`infer`, `infer_multi`, `unload`) |
| `aive/models/{registry,downloader}.py` | Model registry + HF downloads w/ sha256 verify & resume |
| `assets/models/manifest.json` | All models: URLs, hashes, min VRAM, backends, notes |
| `packaging/aive.spec`, `packaging/BUILD.md`, `packaging/build.ps1` | PyInstaller spec + build docs/scripts |
| `docs/design.md`, `docs/plan.md`, `docs/user-guide.md`, `docs/seedvr2.md` | Design, milestone plan, user guide, SeedVR deep-dive |

## 6. Known open items / non-goals (do not re-litigate without the user)
- **FILM interpolator: intentionally absent.** User asked to investigate GMFSS→M2M→FILM; FILM's TRT build
  failed at 960x1280 and the user then said "remove FILM because is not working". Not in manifest/registry.
- **amt_sicdia removed** — replaced by real AMT-S/L CUDA models (commit `0c33738`).
- SeedVR: one-step inference (CFG 1.0, 1 step) per upstream defaults; wavelet color-fix keeps source colors;
  cannot be used for depth post-upscale (per-frame path only).
- Checkpoint resume is keyed on input file + content-affecting settings fingerprint; stale chunks discarded.

## 7. Commands cheat-sheet
```powershell
# compile check (fast)
C:\Python314\python.exe -m py_compile aive/core/orchestrator.py aive/inference/trt.py aive/stages/upscale/stage.py aive/stages/interpolate/stage.py

# full test suite (~90 s, no GPU needed)
cd D:\Code\ai-video-enhancer && C:\Python314\python.exe -m pytest tests/ -q

# rebuild bundle (5–15 min)
C:\Python314\python.exe -m PyInstaller packaging\aive.spec --noconfirm

# run the app (user's test target)
D:\Code\ai-video-enhancer\dist\ai-video-enhancer\ai-video-enhancer.exe
```
