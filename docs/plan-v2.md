# Implementation Plan (v2) — AI Video Enhancer

> **Status:** Code-complete & unit-tested · November 2026  
> **Companions:** [design-v2.md](design-v2.md) · [specs.md](specs.md)

---

## Milestone M11: Modern Transformers, Widescreen & 2D-to-3D Stereoscopy

### Scope & Delivered Features

| # | Feature | Details | Deliverable | Status |
|---|---|---|---|---|
| 1 | **Modern Transformer SR Models** | Hybrid Attention Transformer (HAT, CVPR 2023) & SwinIR-Large (ICCV 2021) | `aive/stages/upscale/_hat_arch.py`<br>`aive/stages/upscale/_swinir_arch.py`<br>`aive/stages/upscale/sr_model.py` | ✅ Verified |
| 2 | **Modern Transformer FI Models** | EMA-VFI (CVPR 2023) Inter-Frame Cross-Attention Transformer | `aive/stages/interpolate/ema_vfi_model.py`<br>`aive/stages/interpolate/stage.py` | ✅ Verified |
| 3 | **Widescreen Video Expansion** | Aspect ratio conversion (4:3 to 16:9/21:9) via Smart Anamorphic Superview, Ambient Outfill, and Generative Outpainting with optical flow | `aive/stages/widescreen/stage.py`<br>`aive/stages/widescreen/__init__.py` | ✅ Verified |
| 4 | **2D-to-3D Stereoscopy (DAv3)** | Depth-Image-Based Rendering (DIBR): Half-SBS, Full-SBS, Red-Cyan Anaglyph (Dubois), Over-Under, with convergence, separation, and inpainting | `aive/stages/depth/stereo3d.py`<br>`aive/stages/depth/depth_pass.py`<br>`aive/stages/depth/writer.py`<br>`aive/stages/depth/chunk_stream.py` | ✅ Verified |
| 5 | **Pipeline & Settings Integration** | Extensible stage chain in orchestrator; settings persistence in `aive/config.py` with filesystem sandbox resilience | `aive/config.py`<br>`aive/core/orchestrator.py` | ✅ Verified |
| 6 | **GUI Controls** | PySide6 controls for Widescreen expansion and 2D-to-3D stereoscopic rendering | `aive/ui/pages/settings_page.py` | ✅ Verified |
| 7 | **Test Suite** | Unit tests for 3D stereoscopy, widescreen transformations, and transformer models | `tests/test_stereo3d.py`<br>`tests/test_widescreen.py`<br>`tests/test_modern_models.py` | ✅ 43/43 Pass |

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
  - `anamorphic_smart_expand()`: Retains central 60% at 1:1 aspect ratio, smoothly warping the lateral 20% on each side.
  - `ambient_fill_expand()`: Centers original video with blurred, dimmed reflection wings and subtle drop shadows.
  - `generative_outpaint_frame()`: Extrapolates borders using boundary synthesis with smooth alpha seam blending.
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
- Ran full test suite across new and core test files:
  - `tests/test_modern_models.py` (6 passed)
  - `tests/test_stereo3d.py` (4 passed)
  - `tests/test_widescreen.py` (5 passed)
  - `tests/test_depth_pass_wiring.py` (8 passed)
  - `tests/test_ui_smoke.py` (7 passed)
  - `tests/test_no_undefined_names.py` (3 passed)
  - `tests/test_no_console_windows.py` (10 passed)
  - **Total:** 43 passed in 9.36s.
