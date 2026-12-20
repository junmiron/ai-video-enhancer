# Architecture Design & Code Review (v2) — AI Video Enhancer

> **Status:** Code-complete & unit-tested · November 2026  
> **Target Environment:** Windows 11 · NVIDIA RTX 5090 (32 GB VRAM, Blackwell) · Python 3.14 · PySide6 GUI  
> **Companions:** [specs.md](specs.md) (technical specifications) · [plan.md](plan.md) (milestone plan)

---

## 1. Code Review of the Existing System

### 1.1 Pipeline Orchestration & Memory Lifecycle (`aive/core/orchestrator.py`)
- **Stage Lifecycle & Eager Materialization Tradeoff**:
  In commit `141f92d` (Fix #4), to guarantee that consecutive pipeline stages never co-reside in GPU VRAM (e.g. SeedVR DiT ~6 GiB + Video-VAE alongside GMFSS), stage processing was transitioned from lazy generators to eager execution per segment:
  ```python
  stream = list(_counting_frames(st.process(stream, ctx), st.name, per_stage_counts[idx], emit=_emit))
  ```
  *Finding*: While this successfully ensures the preceding stage's model is unloaded (`finished.unload()` + `torch.cuda.empty_cache()`) before the subsequent stage loads, `list(...)` forces all uncompressed frames of an entire scene segment into system RAM.
  - *Risk*: For a 600-frame 4K segment (3840×2160 uint8, 3 channels), holding uncompressed frames in RAM requires **~15 GB of RAM**. Segments exceeding 1,200 frames can cause severe OS paging or out-of-memory errors.
  - *Fix (implemented, Dec 2026)*: `aive/core/frame_spool.py` (`FrameSpool`). Each non-final stage finishes eagerly into a raw HWC-uint8 temp file under the job workspace (`store.dir/spool`), its model is unloaded, and the next stage streams that file; the last stage streams straight into the lossless encoder. Spool files are deleted on success, cancel and error. Peak RAM is now one frame + model buffers instead of a whole segment. Multi-pass SR uses the same spool between passes, and `QAStage.unload()` clears the cached restore runners (`clear_restore_runner_cache()`), so the "stages never co-reside" invariant holds for QA too.

- **Pipeline Chain Extensibility**:
  `build_stage_chain` originally supported only a fixed permutation of `interpolate` and `upscale` (`fi_first` vs `sr_first`), followed by optional `qa`.
  - *Design Evolution*: Extended to a modular stage sequence:
    $$\text{Widescreen} \longrightarrow [\text{Interpolate} \longleftrightarrow \text{Upscale}] \longrightarrow \text{Artifact QA} \longrightarrow \text{Lossless Chunks} \longrightarrow \text{Encode} \longrightarrow \text{Depth/Stereo 3D}$$

- **Filesystem & Sandbox Resilience**:
  In sandbox or restricted environments without write permissions to `%LOCALAPPDATA%` or `%APPDATA%`, `mkdir` originally raised uncaught `PermissionError`.
  - *Design Evolution*: Implemented active writability probing in `aive/config.py` (`data_dir()`, `model_cache_dir()`, `workspaces_dir()`) with automated graceful fallback to system temporary directories.

---

## 2. Improved Architecture Design (v2)

```
+----------------------------------------------------------------------------------------------------+
|                                    AIVE MODULAR PIPELINE GRAPH                                     |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [Source Video] ---> Ingest & Cut Detection (PySceneDetect)                                        |
|                            |                                                                       |
|                            v                                                                       |
|                     Scene Segments                                                                 |
|                            |                                                                       |
|  +-------------------------v--------------------------------------------------------------------+  |
|  | Per-Segment Pipeline Execution Engine (Memory-Managed Stage Ring)                            |  |
|  |                                                                                              |  |
|  |  [Widescreen Adaptation Stage]                                                               |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |  |  Mode A: Smart Anamorphic Superview (1:1 centre plateau - geometry-capped - + smooth edge stretch) |  |  |
|  |  |  Mode B: Ambient Outfill (edge-matched blurred reflection wings + soft shadow borders) |  |  |
|  |  |  Mode C: Mirror Outfill (mirrored margins + feathered seam; not generative)            |  |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |                                           |                                                  |  |
|  |                                           v                                                  |  |
|  |  [Frame Interpolation Stage]                                                                 |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |  |  CNN: RIFE 4.25 (Heavy / Balanced / Lite)                                              |  |  |
|  |  |  Transformer: EMA-VFI (Inter-Frame Cross-Attention) / AMT-S / AMT-L / FILM             |  |  |
|  |  |  CNN: GMFSS / M2M                                                                       |  |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |                                           |                                                  |  |
|  |                                           v                                                  |  |
|  |  [Super-Resolution / Upscale Stage]                                                          |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |  |  Transformer: HAT (Hybrid Attention Transformer) / SwinIR x4                          |  |  |
|  |  |  Temporal clip SR: VRT x4 / RVRT x4 / BasicVSR++ x4 (windowed, CUDA)                   |  |  |
|  |  |  Diffusion DiT: SeedVR2-3B (Temporal Video Diffusion SR)                              |  |  |
|  |  |  CNN / Compact: Real-ESRGAN x4plus / ShuffleCUGAN x2 / SPAN v2                         |  |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |                                           |                                                  |  |
|  |                                           v                                                  |  |
|  |  [Artifact QA / AI Restoration Stage]                                                        |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  |  |  SCUNet (Denoise/Flicker) + deepDeband-f (Banding) + Flow-stabilized repair            |  |  |
|  |  +----------------------------------------------------------------------------------------+  |  |
|  +-------------------------------------------|--------------------------------------------------+  |
|                                              |                                                     |
|                                              v                                                     |
|                       Lossless Segment Chunks (FFV1 in MKV)                                        |
|                                              |                                                     |
|                                              v                                                     |
|                        Final Assembly & Main Video Encode                                          |
|                          (H.265 Main10 Anime / NVENC 10-bit)                                       |
|                                              |                                                     |
|                                              +----------------------------+                        |
|                                              |                            |                        |
|                                              v                            v                        |
|                                   [Enhanced 2D Video]        [Depth & 2D-to-3D Stereo Pass]        |
|                                                               +----------------------------------+ |
|                                                               | Depth Anything V3 Local Inference| |
|                                                               | (Streaming Multi-View Windowed)  | |
|                                                               +----------------------------------+ |
|                                                                               |                    |
|                                                                               v                    |
|                                                                 [DIBR Stereoscopic 3D Engine]      |
|                                                                 * Disparity & Convergence Warping  |
|                                                                 * Disocclusion Inpainting          |
|                                                                 * Synthesize Left & Right Views    |
|                                                                 * Outputs:                         |
|                                                                   - Half-SBS (3D TV / VR)          |
|                                                                   - Full-SBS (2W x H VR)           |
|                                                                   - Red-Cyan Anaglyph (Universal)  |
|                                                                   - Over-Under (Half-OU / Full-OU) |
+----------------------------------------------------------------------------------------------------+
```

### 2.1 Core Architectural Principles

1. **Strict RAII Stage Memory Isolation**:
   Every pipeline runner adheres to a uniform `unload()` protocol: releases PyTorch GPU tensors, unbinds TensorRT execution contexts, clears CUDA allocator memory pools (`torch.cuda.empty_cache()`), and invokes Python garbage collection (`gc.collect()`). Consecutive stages never co-reside in GPU VRAM — including the QA stage (its SCUNet / deepDeband-f / RIFE repair runners are unloaded and their cache cleared by `QAStage.unload()`). FILM additionally budgets its own VRAM (`free_vram_bytes()`) and falls back to 64-px tiled inference.

2. **DIBR (Depth-Image-Based Rendering) Subsystem**:
   A dedicated vector-accelerated stereo synthesizer utilizing Depth-Anything-V3 dense depth maps to compute horizontal parallax disparity with customizable convergence depth planes, zero-plane pinning, interocular distance, and inpainting of occlusion shadows.

3. **Aspect-Ratio Adaptation Subsystem**:
   Pre-processing stage that adapts non-widescreen content (4:3, 1:1, vertical 9:16) to 16:9 or 21:9: a geometry-capped 1:1 centre plateau with smooth lateral stretch (Mode A), blurred ambient wings (Mode B) or mirrored wings with a feathered seam (Mode C). Frame-local — no optical-flow temporal processing.
