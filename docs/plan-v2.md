# Implementation Plan (v2) — AI Video Enhancer

> **Status:** Code-complete & unit-tested · November 2026; review remediation landed Dec 2026 (see the section at the end)  
> **Companions:** [design-v2.md](design-v2.md) · [specs.md](specs.md)

---

## Milestone M11: Modern Transformers, Widescreen & 2D-to-3D Stereoscopy

### Scope & Delivered Features

| # | Feature | Details | Deliverable | Status |
|---|---|---|---|---|
| 1 | **Modern Transformer SR Models** | Hybrid Attention Transformer (HAT, CVPR 2023) & SwinIR-Large (ICCV 2021) | `aive/stages/upscale/_hat_arch.py`<br>`aive/stages/upscale/_swinir_arch.py`<br>`aive/stages/upscale/sr_model.py` | ✅ Verified |
| 2 | **Modern Transformer FI Models** | EMA-VFI (CVPR 2023) Inter-Frame Cross-Attention Transformer | `aive/stages/interpolate/ema_vfi_model.py`<br>`aive/stages/interpolate/stage.py` | ✅ Verified |
| 3 | **Widescreen Video Expansion** | Aspect ratio conversion (4:3 to 16:9/21:9) via Smart Anamorphic Superview (1:1 centre plateau + capped edge stretch), Ambient Outfill, and Mirror Outfill (persisted id `generative_outpaint`) | `aive/stages/widescreen/stage.py`<br>`aive/stages/widescreen/__init__.py` | ✅ Verified |
| 4 | **2D-to-3D Stereoscopy (DAv3)** | Depth-Image-Based Rendering (DIBR): Half-SBS, Full-SBS, Red-Cyan Anaglyph (Dubois), Over-Under, with convergence, separation, and inpainting | `aive/stages/depth/stereo3d.py`<br>`aive/stages/depth/depth_pass.py`<br>`aive/stages/depth/writer.py`<br>`aive/stages/depth/chunk_stream.py` | ✅ Verified |
| 5 | **Pipeline & Settings Integration** | Extensible stage chain in orchestrator; settings persistence in `aive/config.py` with filesystem sandbox resilience | `aive/config.py`<br>`aive/core/orchestrator.py` | ✅ Verified |
| 6 | **GUI Controls** | PySide6 controls for Widescreen expansion and 2D-to-3D stereoscopic rendering | `aive/ui/pages/settings_page.py` | ✅ Verified |
| 7 | **Test Suite** | Unit tests for 3D stereoscopy, widescreen transformations, transformer models, FILM, face restoration, frame spool, temporal windows, video-restoration SR, QA unload, backend/UI | `tests/test_stereo3d.py`<br>`tests/test_widescreen.py`<br>`tests/test_modern_models.py`<br>`tests/test_face_restoration.py`<br>`tests/test_frame_spool.py`<br>`tests/test_temporal_windows.py`<br>`tests/test_video_restoration_models.py` | ✅ 411 passed, 1 pre-existing failure (see below) |

---

## Execution Phases & Verification Log

### Phase 1: 2D-to-3D Stereoscopic Conversion Engine
- Implemented `aive/stages/depth/stereo3d.py`:
  - `warp_dibr_view()`: Vectorized horizontal disparity remapping with boundary checking and inpainting (Telea, horizontal edge clamp, fast blend).
  - `synthesize_stereo_pair()`: Left and Right synthetic view generation with user-defined separation and convergence plane.
  - `render_anaglyph()`: Photometric Dubois matrix multiplication per pixel for standard Red-Cyan 3D glasses.
  - `render_side_by_side()`: Half-SBS ($W \times H$) and Full-SBS ($2W \times H$).
  - `render_over_under()`: Half-OU ($W \times H$) and Full-OU ($W \times 2H$).
- Updated `aive/stages/depth/chunk_stream.py` with `stream_depth_chunks_with_frames()` to yield synchronized `(frame, depth)` pairs.
- Added `Stereo3DWriter` to `aive/stages/depth/writer.py` for HEVC 10-bit MP4 rendering.

### Phase 2: Widescreen Video Expansion
- Implemented `aive/stages/widescreen/stage.py`:
  - `anamorphic_smart_expand()`: 1:1 centre plateau (capped by geometry: ~33% of width for 4:3→16:9 with the 4x edge-stretch cap) + smoothstep edge stretch; `anamorphic_plan()`/`anamorphic_xmap()` expose the exact mapping.
  - `ambient_fill_expand()`: Centers original video with blurred, dimmed reflection wings and subtle drop shadows.
  - `mirror_outfill_frame()` (alias `generative_outpaint_frame`): fills the wings by mirror-reflecting the adjacent margins with a 16-px feathered seam — a reflection, not generative outpainting (no optical flow).
- Implemented `WidescreenStage` subclassing `Stage`, computing exact output dimensions and prepending to the pipeline stage chain.

### Phase 3: Modern Transformer & Diffusion Super-Resolution
- Implemented `HAT` (`aive/stages/upscale/_hat_arch.py`):
  - Residual Hybrid Attention Groups (RHAG), Hybrid Attention Blocks (HAB), window attention + channel attention, pixel shuffle upsampler.
- Implemented `SwinIR` (`aive/stages/upscale/_swinir_arch.py`):
  - Residual Swin Transformer Blocks (RSTB), shifted-window self-attention.
- Registered `hat_x4` and `swinir_x4` in `sr_model.py` and `manifest.json`.

### Phase 4: Modern Transformer Frame Interpolation
- Implemented `EMAVFINet` and `EMAVFIRunner` (`aive/stages/interpolate/ema_vfi_model.py`):
  - Inter-frame cross-attention transformer, arbitrary timestep conditioning, padding to multiple of 32, fp16 below UHD / fp32 at UHD.
- Registered `ema_vfi` in `stage.py` and `manifest.json`.

### Phase 5: Pipeline, Config, and GUI Integration
- Added Widescreen and 3D Stereoscopy fields to `Settings` and `PipelineConfig`.
- Added active writability test in `aive/config.py` with fallback to temp directory on restricted environments.
- Added GUI controls to `aive/ui/pages/settings_page.py` for Widescreen expansion and 3D stereoscopic format, separation, and convergence.

### Phase 6: Automated Verification
- Initial M11 verification: 43 tests in the new-module files passed.
- **Full suite (2026-12-20):** `python -m pytest tests/ -q` → **411 passed, 1 failed**.
  The single failure is pre-existing and unrelated to the v2 features:
  `tests/test_depth_gpu.py::test_streaming_trt_vs_eager_acceptance` — the fp16
  streaming depth ONNX drifts 3.85 % against a 2 % acceptance bar under TensorRT 11
  (reproduced with and without the TRT fp16-flag fix; the fp16 graph itself
  quantises the drift).

---

## Review Remediation (Dec 2026)

Applied after the code review of the WIP branch (commit `bdb0f60` and follow-ups):

| Area | Finding -> Resolution |
|---|---|
| Test suite | 12 WIP test failures fixed (backend kwarg in fakes, non-hermetic QA repair tests, FI runner cache signature). |
| Face restoration | 9 manifest models advertised with a placeholder network -> real CodeFormer + GFPGAN v1.4 on vendored upstream archs, strict official-checkpoint loads, strength knob no longer applied twice. |
| VRAM lifecycle | `list(...)` per stage (~15 GB/segment) -> `FrameSpool`; QA cached runners now unloaded (`QAStage.unload()`); multi-pass SR spools and unloads between passes. |
| Streaming depth / TRT | TRT >= 11 has no `BuilderFlag.FP16`: stop forcing per-layer HALF (it defeated the fp16 ONNX fp32 blocklist). Known 3.85 % fp16 drift remains open (see above). |
| Video restoration SR | VRT / RVRT / BasicVSR++ wired for real: sliding-window inference (`aive/core/temporal_windows.py`), 64-aligned padding, per-model windows. |
| Backends | `inference_backend` now reaches the default SR pass, FI and SR; Vulkan/NCNN option removed (no installable binding honours `runner(img0, img1, t)`); manifest `onnx`/`vulkan` flags corrected; ONNX documented as SR-only. |
| FILM | Kept, on the official TorchScript checkpoint: fp16 on GPU (4K ~11.3 GiB), VRAM-budgeted 64-px tiled fallback, CUDA-OOM retry; home-grown FilmNet deleted. |
| Widescreen | Mode A mapping rewritten: exact 1:1 centre plateau capped by geometry (~33 % of width for 4:3->16:9 with the 4x edge cap), smooth edge stretch, vectorised. Mode C renamed/documented honestly (mirror outfill, no optical flow). |
| 3D stereoscopy | Anaglyph channel order fixed: `render_stereo_frame` takes RGB; `depth_pass.render_stereo_bgr()` converts from the BGR pipeline (red no longer lands in the blue channel). |
| Docs / manifest | specs.md, design-v2.md, plan-v2.md, licenses.md, README.md, user-guide.md aligned with the code; 32-model manifest. |

Remaining (not in this pass): GPU-test markers + `addopts` (`#10`), multi-pass SR UI polish (`#16`), the fp16 depth drift above.
