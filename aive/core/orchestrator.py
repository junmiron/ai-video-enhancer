"""Pipeline orchestrator: runs stages per scene segment with checkpointing.

Stage order follows design.md (TAS-proven): interpolate -> upscale -> QA/restore.
M2 plugs in InterpolateStage; M3/M4 append UpscaleStage / QAStage via
build_stage_chain(). When interpolation is enabled the output frame rate differs
from the source: per-segment lossless chunks and the final encode both use the
output fps, and progress accounting uses exact gap_plan slot counts.
"""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from ..config import Settings, reports_dir, workspaces_dir
from ..stages.encode import concat_encode, encode_lossless
from ..stages.ingest import MediaInfo, decode_frames, probe
from ..stages.interpolate.gapplan import estimate_output_frames  # pure Python, no torch
from ..stages.scenes import detect_scenes
from .checkpoint import CheckpointStore, Segment
from .frame_spool import FrameSpool
from .events import (
    ErrorEvent,
    JobFinished,
    JobStarted,
    StageFinished,
    StageProgress,
    StageStarted,
)
from .jobqueue import ControlToken, PipelineCancelled  # noqa: F401 - re-export (stages import from jobqueue)

log = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    scene_split: bool = True
    output_codec: str = "x265-10bit-anime"
    crf: int = 19
    container: str = "mp4"
    audio_output_format: str = "m4a"  # m4a | flac | wav | mp3 | opus (audio-only jobs)
    image_output_format: str = "png"  # png | jpeg | webp (image jobs)
    image_quality: int = 95  # JPEG / WebP quality (1..100)
    audio_passthrough: bool = True
    # SDR -> HDR10 conversion at final encode (algorithmic; see aive.stages.encode)
    hdr_enabled: bool = False
    hdr_peak_nits: int = 1000  # 600 | 1000 | 1500 | 2000 | 4000
    # Audio enhancement at final encode (FFmpeg filter pass; aive/stages/audio)
    audio_enhance_enabled: bool = False
    audio_enhance_mode: str = "denoise"  # denoise | upsample48k | denoise_upsample48k | loudnorm
    audio_denoise: str = "rnnoise_sh"  # rnnoise_sh | rnnoise_mp | afftdn
    audio_source: str | None = None  # external audio file instead of the video's own track
    audio_sr_model: str = "basic"  # AudioSR checkpoint for separate_sr_* modes
    audio_sr_steps: int = 50  # AudioSR DDIM steps
    audio_separator: str = "demucs"  # demucs | deformer_m | deformer_s | deformer_paper | deformer_paper_adv
    audio_overtone_variant: str = "base"  # overtone mode: base | small
    audio_overtone_steps: int = 2  # overtone mode: flow-matching steps
    keep_workspace: bool = False
    # Stage order (design.md §3.1): fi_first (TAS-proven, fast) | sr_first (max motion detail).
    stage_order: str = "fi_first"

    # Frame interpolation (M2)
    fi_enabled: bool = False
    fi_model: str = "rife_425"  # registry name
    fi_target_fps: float | None = None  # wins over multiplier when set
    fi_multiplier: int | None = None  # used when target fps is unset (default x2)
    fi_dedup_threshold: float = 0.0  # mean abs diff in [0,1]; 0 disables de-duplication

    # Super-resolution (M3)
    sr_enabled: bool = False
    sr_model: str = "shufflecugan_x2"  # registry name (task=sr)
    sr_scale: int | None = None  # target output scale; None -> model's native scale
    sr_passes: list = field(default_factory=list)  # list of {"model": str, "scale": int} for staged multi-pass SR
    # Temporal stability / optimized end-to-end flow
    optimized_flow: bool = False
    preclean_enabled: bool = False
    preclean_strength: float = 1.0
    deflicker_enabled: bool = False
    deflicker_size: int = 10
    sr_lanczos_blend: float = 0.0
    grain_enabled: bool = False
    grain_strength: float = 1.5
    # SDXL "HiRes Fix" detail pass (tiled img2img at low denoise)
    sdxl_hires_enabled: bool = False  # run the SDXL detail pass after the upscale passes (or alone)
    sdxl_hires_scale: int = 1  # 1 = detail only (same size), 2/3/4 = also upscale
    sdxl_prompt: str = ""
    sdxl_negative: str = ""
    sdxl_denoise: float = 0.30
    sdxl_steps: int = 25
    sdxl_cfg: float = 5.0
    sdxl_tile: int = 1024
    sdxl_overlap: int = 128
    sdxl_seed: int = 42
    # LTX-2.5 (WanGP) video upscale (model ltx25_x2): "refine" = Refine Details IC-LoRA (tiled
    # fusion over the Lanczos-resized source; keeps framing/exposure/colour), "pixel" = the
    # creative Pixel Spatial Upscaler (re-renders and can hallucinate).
    ltx_upscale_mode: str = "refine"
    ltx_refine_prompt: str = ""  # style-only prompt (sharpness/texture/grain/light); empty = WanGP default
    ltx_refine_gentle: bool = True  # start from the source latents, 3 steps (closest to the source)
    ltx_refine_window: int = 97  # refiner temporal window in frames (49..121, step 8)
    ltx_refine_tiles: int = 0  # tiles per model call (0 = auto from free VRAM, max 16)
    ltx_enabled: bool = False  # add the LTX-2.5 pass (model ltx25_x2) after the upscale passes (or alone)
    ltx_scale: int = 2  # 1 = detail only (same size), 2 = x2
    # Ideogram 4.6 AI image edit (Image-tab jobs only — the video pipeline ignores these)
    ideogram_enabled: bool = False
    ideogram_prompt: str = ""
    ideogram_variant: str = "fp8"
    ideogram_steps: int = 12  # shared AI-edit Steps (Ideogram 12, Qwen-Image-Edit 40)
    ideogram_seed: int = 0
    ideogram_snapback: bool = True
    ai_edit_model: str = "ideogram"  # "ideogram" | "qwen" | "qwen_angles" (AI image edit engine, Image tab)
    qwen_edit_guidance: float = 4.0  # Qwen-Image-Edit true_cfg_scale
    qwen_edit_angles_azimuth: str = "front view"  # Multiple Angles LoRA: azimuth descriptor
    qwen_edit_angles_elevation: str = "eye-level shot"
    qwen_edit_angles_distance: str = "medium shot"
    qwen_edit_angles_strength: float = 0.9  # Multiple Angles LoRA strength (0.8-1.0)

    # Artifact QA / restore (M4) — design.md §4.4 user controls
    qa_enabled: bool = True
    qa_mode: str = "auto"  # auto | detect_only | manual
    qa_proxy_height: int = 720
    qa_window_size: int = 7
    qa_min_severity: float = 0.15
    # Per-artifact sensitivity in [0,1] (design.md §4.4; M6 UI sliders).
    qa_sens_flicker: float = 0.5
    qa_sens_ghosting: float = 0.5
    qa_sens_banding: float = 0.5
    qa_sens_halo: float = 0.5
    qa_sens_lineart: float = 0.5
    qa_sens_color_drift: float = 0.5
    qa_sens_regression: float = 0.5
    # Manual mode: which artifact types are active (design.md §4.4).
    qa_manual_artifacts: list = field(
        default_factory=lambda: [
            "flicker", "ghosting", "banding", "halo", "lineart", "color_drift", "regression",
        ]
    )
    qa_ai_repairs: bool = True

    # Widescreen aspect-ratio expansion
    widescreen_enabled: bool = False
    widescreen_target_aspect: str = "16:9"  # 16:9 | 21:9 | custom
    widescreen_mode: str = "anamorphic_smart"  # anamorphic_smart | ambient_fill | generative_outpaint | ltx_outpaint | ideogram_outpaint
    widescreen_center_safe: float = 0.60
    widescreen_blur: int = 45
    widescreen_outpaint_resolution: str = "auto"  # ltx_outpaint canvas: auto | WxH
    widescreen_outpaint_prompt: str = ""
    widescreen_outpaint_seed: int = 42
    widescreen_outpaint_strength: float = 0.5  # ideogram_outpaint: Outpaint LoRA strength

    # Face restoration
    face_enabled: bool = False
    face_model: str = "codeformer"
    face_fidelity: float = 0.90
    face_detection_threshold: float = 0.50
    # Temporal-stability workflow for face restoration
    face_temporal_flow: bool = False
    face_temporal_smooth: float = 0.35
    face_anchor_blend: float = 0.15
    face_preclean: float = 1.0

    # Depth map pass (M5) & 2D-to-3D Stereoscopy — independent output, runs after enhance
    depth_enabled: bool = False
    depth_model: str = "depth_anything_3_small"  # registry name (task=depth): depth_anything_3_small | limbo_v2 | ...
    depth_output: str = "mp4_10bit"  # mp4_10bit | png16
    depth_quality: str = "high"  # per-frame models only: high | medium | low
    depth_window: int = 8  # streaming models: 4 | 8 | 16 | 32 (TAS default is 32)
    depth_post_upscale: bool = False  # advanced: run frames through the SR runner first
    stereo_enabled: bool = False
    stereo_format: str = "half_sbs"
    stereo_separation: float = 0.02
    stereo_convergence: float = 0.5
    stereo_inpaint: str = "fast"

    # Hardware acceleration / inference backend preference
    inference_backend: str = "auto"  # auto | tensorrt | cuda | onnx (SR only)

    @classmethod
    def from_settings(cls, s: Settings) -> "PipelineConfig":
        return cls(
            scene_split=s.scene_split,
            output_codec=s.output_codec,
            crf=s.crf,
            container=s.container,
            audio_output_format=str(getattr(s, "audio_output_format", "m4a") or "m4a"),
            image_output_format=str(getattr(s, "image_output_format", "png") or "png"),
            image_quality=int(getattr(s, "image_quality", 95) or 95),
            audio_passthrough=s.audio_passthrough,
            hdr_enabled=bool(getattr(s, "hdr_enabled", False)),
            hdr_peak_nits=int(getattr(s, "hdr_peak_nits", 1000)),
            audio_enhance_enabled=bool(getattr(s, "audio_enhance_enabled", False)),
            audio_enhance_mode=getattr(s, "audio_enhance_mode", "denoise"),
            audio_denoise=getattr(s, "audio_denoise", "rnnoise_sh"),
            audio_source=getattr(s, "audio_source", None),
            audio_sr_model=getattr(s, "audio_sr_model", "basic"),
            audio_sr_steps=int(getattr(s, "audio_sr_steps", 50) or 50),
            audio_separator=getattr(s, "audio_separator", "demucs"),
            audio_overtone_variant=getattr(s, "audio_overtone_variant", "base"),
            audio_overtone_steps=int(getattr(s, "audio_overtone_steps", 2) or 2),
            keep_workspace=s.keep_workspace,
            stage_order=s.stage_order,
            fi_enabled=s.fi_enabled,
            fi_model=s.fi_model,
            fi_target_fps=s.fi_target_fps,
            fi_multiplier=s.fi_multiplier,
            fi_dedup_threshold=s.fi_dedup_threshold,
            sdxl_hires_enabled=bool(getattr(s, "sdxl_hires_enabled", False)),
            sdxl_hires_scale=int(getattr(s, "sdxl_hires_scale", 1) or 1),
            sdxl_prompt=getattr(s, "sdxl_prompt", "") or "",
            sdxl_negative=getattr(s, "sdxl_negative", "") or "",
            sdxl_denoise=float(getattr(s, "sdxl_denoise", 0.30) or 0.30),
            sdxl_steps=int(getattr(s, "sdxl_steps", 25) or 25),
            sdxl_cfg=float(getattr(s, "sdxl_cfg", 5.0) or 5.0),
            sdxl_tile=int(getattr(s, "sdxl_tile", 1024) or 1024),
            sdxl_overlap=int(getattr(s, "sdxl_overlap", 128) or 128),
            sdxl_seed=int(getattr(s, "sdxl_seed", 42) or 42),
            ltx_upscale_mode=str(getattr(s, "ltx_upscale_mode", "refine") or "refine"),
            ltx_refine_prompt=str(getattr(s, "ltx_refine_prompt", "") or ""),
            ltx_refine_gentle=bool(getattr(s, "ltx_refine_gentle", True)),
            ltx_refine_window=int(getattr(s, "ltx_refine_window", 97) or 97),
            ltx_refine_tiles=int(getattr(s, "ltx_refine_tiles", 0) or 0),
            ltx_enabled=bool(getattr(s, "ltx_enabled", False)),
            ltx_scale=int(getattr(s, "ltx_scale", 2) or 2),
            ideogram_enabled=bool(getattr(s, "ideogram_enabled", False)),
            ideogram_prompt=str(getattr(s, "ideogram_prompt", "") or ""),
            ideogram_variant=str(getattr(s, "ideogram_variant", "fp8") or "fp8"),
            ideogram_steps=int(getattr(s, "ideogram_steps", 12) or 12),
            ideogram_seed=int(getattr(s, "ideogram_seed", 0) or 0),
            ideogram_snapback=bool(getattr(s, "ideogram_snapback", True)),
            ai_edit_model=str(getattr(s, "ai_edit_model", "ideogram") or "ideogram"),
            qwen_edit_guidance=float(
                4.0 if getattr(s, "qwen_edit_guidance", 4.0) is None else s.qwen_edit_guidance
            ),
            qwen_edit_angles_azimuth=str(getattr(s, "qwen_edit_angles_azimuth", "front view") or "front view"),
            qwen_edit_angles_elevation=str(getattr(s, "qwen_edit_angles_elevation", "eye-level shot") or "eye-level shot"),
            qwen_edit_angles_distance=str(getattr(s, "qwen_edit_angles_distance", "medium shot") or "medium shot"),
            qwen_edit_angles_strength=float(
                0.9 if getattr(s, "qwen_edit_angles_strength", 0.9) is None else s.qwen_edit_angles_strength
            ),
            optimized_flow=bool(getattr(s, "optimized_flow", False)),
            preclean_enabled=bool(getattr(s, "preclean_enabled", False)),
            preclean_strength=float(getattr(s, "preclean_strength", 1.0) or 1.0),
            deflicker_enabled=bool(getattr(s, "deflicker_enabled", False)),
            deflicker_size=int(getattr(s, "deflicker_size", 10) or 10),
            sr_lanczos_blend=float(getattr(s, "sr_lanczos_blend", 0.0) or 0.0),
            grain_enabled=bool(getattr(s, "grain_enabled", False)),
            grain_strength=float(getattr(s, "grain_strength", 1.5) or 1.5),
            sr_enabled=s.sr_enabled,
            sr_model=s.sr_model,
            sr_scale=s.sr_scale,
            sr_passes=list(getattr(s, "sr_passes", [])),
            qa_enabled=s.qa_enabled,
            qa_mode=s.qa_mode,
            qa_proxy_height=s.qa_proxy_height,
            qa_window_size=s.qa_window_size,
            qa_min_severity=s.qa_min_severity,
            qa_sens_flicker=s.qa_sens_flicker,
            qa_sens_ghosting=s.qa_sens_ghosting,
            qa_sens_banding=s.qa_sens_banding,
            qa_sens_halo=s.qa_sens_halo,
            qa_sens_lineart=s.qa_sens_lineart,
            qa_sens_color_drift=s.qa_sens_color_drift,
            qa_sens_regression=s.qa_sens_regression,
            qa_manual_artifacts=list(s.qa_manual_artifacts),
            qa_ai_repairs=s.qa_ai_repairs,
            widescreen_enabled=s.widescreen_enabled,
            widescreen_target_aspect=s.widescreen_target_aspect,
            widescreen_mode=s.widescreen_mode,
            widescreen_center_safe=s.widescreen_center_safe,
            widescreen_blur=s.widescreen_blur,
            widescreen_outpaint_resolution=getattr(s, "widescreen_outpaint_resolution", "auto") or "auto",
            widescreen_outpaint_prompt=getattr(s, "widescreen_outpaint_prompt", "") or "",
            widescreen_outpaint_seed=int(getattr(s, "widescreen_outpaint_seed", 42) or 42),
            widescreen_outpaint_strength=float(
                0.5 if getattr(s, "widescreen_outpaint_strength", 0.5) is None else s.widescreen_outpaint_strength
            ),
            face_enabled=s.face_enabled,
            face_model=s.face_model,
            face_fidelity=s.face_fidelity,
            face_detection_threshold=s.face_detection_threshold,
            face_temporal_flow=bool(getattr(s, "face_temporal_flow", False)),
            face_temporal_smooth=float(0.35 if getattr(s, "face_temporal_smooth", None) is None else s.face_temporal_smooth),
            face_anchor_blend=float(0.15 if getattr(s, "face_anchor_blend", None) is None else s.face_anchor_blend),
            face_preclean=float(1.0 if getattr(s, "face_preclean", None) is None else s.face_preclean),
            depth_enabled=s.depth_enabled,
            depth_model=s.depth_model,
            depth_output=s.depth_output,
            depth_quality=s.depth_quality,
            depth_window=s.depth_window,
            depth_post_upscale=s.depth_post_upscale,
            stereo_enabled=s.stereo_enabled,
            stereo_format=s.stereo_format,
            stereo_separation=s.stereo_separation,
            stereo_convergence=s.stereo_convergence,
            stereo_inpaint=s.stereo_inpaint,
            inference_backend=getattr(s, "inference_backend", "auto"),
        )

    def interpolate_config(self):
        """InterpolateConfig for this pipeline, or None when FI is disabled."""
        if not self.fi_enabled:
            return None
        from ..stages.interpolate.stage import InterpolateConfig  # lazy: pulls torch deps

        return InterpolateConfig(
            enabled=True,
            model=self.fi_model,
            target_fps=self.fi_target_fps,
            multiplier=self.fi_multiplier,
            dedup_threshold=self.fi_dedup_threshold,
            backend=self.inference_backend,
        )

    def upscale_config(self):
        """UpscaleConfig for this pipeline, or None when no upscale pass is enabled.

        A pass is enabled by "Enable AI upscaling" (SR), the SDXL HiRes Fix checkbox or the
        LTX-2.5 checkbox — the latter two append their pass (or run alone).
        """
        if not self.sr_enabled and not self.sdxl_hires_enabled and not self.ltx_enabled:
            return None
        from ..stages.upscale.stage import SRPassConfig, UpscaleConfig  # lazy: pulls torch deps

        passes = []
        raw_passes = getattr(self, "sr_passes", None) or []
        if self.sr_enabled:
            for p in raw_passes:
                if isinstance(p, dict) and p.get("model"):
                    passes.append(SRPassConfig(model=p["model"], scale=p.get("scale"), backend=p.get("backend", self.inference_backend)))
                elif isinstance(p, SRPassConfig):
                    passes.append(p)
            if not passes and (self.sdxl_hires_enabled or self.ltx_enabled):
                # keep the classic single pass when an extra pass is appended below
                passes = [SRPassConfig(model=self.sr_model, scale=self.sr_scale, backend=self.inference_backend)]
        if self.ltx_enabled and not any(p.model == "ltx25_x2" for p in passes):
            # LTX-2.5 (Refine Details by default) as its own pass: after the SR passes, before SDXL
            passes.append(SRPassConfig(model="ltx25_x2", scale=max(1, min(2, int(self.ltx_scale or 2))),
                                       backend=self.inference_backend))
        if self.sdxl_hires_enabled:
            scale = max(1, min(4, int(self.sdxl_hires_scale or 1)))
            model = "sdxl_hires_x4" if scale >= 3 else "sdxl_hires_x2"
            passes.append(SRPassConfig(model=model, scale=scale, backend=self.inference_backend))

        return UpscaleConfig(
            enabled=True,
            model=self.sr_model,
            scale=self.sr_scale,
            passes=passes,
            backend=self.inference_backend,
            lanczos_blend=self.effective_lanczos_blend(),
            sdxl_prompt=self.sdxl_prompt,
            sdxl_negative=self.sdxl_negative,
            sdxl_denoise=self.sdxl_denoise,
            sdxl_steps=self.sdxl_steps,
            sdxl_cfg=self.sdxl_cfg,
            sdxl_tile=self.sdxl_tile,
            sdxl_overlap=self.sdxl_overlap,
            sdxl_seed=self.sdxl_seed,
            ltx_upscale_mode=self.ltx_upscale_mode,
            ltx_refine_prompt=self.ltx_refine_prompt,
            ltx_refine_gentle=self.ltx_refine_gentle,
            ltx_refine_window=self.ltx_refine_window,
            ltx_refine_tiles=self.ltx_refine_tiles,
        )

    def qa_config(self):
        """QAConfig for this pipeline, or None when QA is disabled."""
        if not self.qa_enabled:
            return None
        from ..stages.qa.findings import ArtifactType  # cheap (no cv2/torch)
        from ..stages.qa.stage import QAConfig  # lazy: pulls cv2 deps

        sens = {
            "flicker": float(self.qa_sens_flicker),
            "ghosting": float(self.qa_sens_ghosting),
            "banding": float(self.qa_sens_banding),
            "halo": float(self.qa_sens_halo),
            "lineart": float(self.qa_sens_lineart),
            "color_drift": float(self.qa_sens_color_drift),
            "regression": float(self.qa_sens_regression),
        }
        enabled = {a.value: a.value in self.qa_manual_artifacts for a in ArtifactType.all()}
        return QAConfig(
            enabled=True,
            ai_repairs=self.qa_ai_repairs,
            mode=self.qa_mode,
            proxy_height=self.qa_proxy_height,
            window_size=self.qa_window_size,
            min_severity=self.qa_min_severity,
            sensitivity=sens,
            enabled_artifacts=enabled,
        )

    def widescreen_config(self):
        """WidescreenConfig for this pipeline, or None when widescreen is disabled."""
        if not self.widescreen_enabled:
            return None
        from ..stages.widescreen.stage import WidescreenConfig  # lazy: pulls cv2 deps

        return WidescreenConfig(
            enabled=True,
            target_aspect=self.widescreen_target_aspect,
            mode=self.widescreen_mode,
            center_safe_ratio=self.widescreen_center_safe,
            ambient_blur=self.widescreen_blur,
            outpaint_resolution=self.widescreen_outpaint_resolution,
            outpaint_prompt=self.widescreen_outpaint_prompt,
            outpaint_seed=self.widescreen_outpaint_seed,
            outpaint_strength=self.widescreen_outpaint_strength,
            outpaint_variant=str(getattr(self, "ideogram_variant", "") or "fp8"),
        )

    def face_config(self):
        """FaceConfig for this pipeline, or None when face restoration is disabled."""
        if not self.face_enabled:
            return None
        from ..stages.face.stage import FaceConfig  # lazy: pulls cv2 and torch deps

        # The optimized end-to-end flow also switches the face stage to the temporal workflow.
        temporal = bool(self.face_temporal_flow or self.optimized_flow)
        return FaceConfig(
            enabled=True,
            model=self.face_model,
            fidelity=self.face_fidelity,
            detection_threshold=self.face_detection_threshold,
            temporal_flow=temporal,
            temporal_smooth=self.face_temporal_smooth,
            anchor_blend=self.face_anchor_blend,
            preclean=self.face_preclean,
        )

    def depth_config(self):
        """DepthPassConfig for this pipeline, or None when the depth pass is disabled."""
        if not self.depth_enabled and not self.stereo_enabled:
            return None
        from ..stages.depth.depth_pass import DepthPassConfig  # lazy: pulls cv2 deps

        sr_model = self.sr_model if self.sr_enabled else None
        return DepthPassConfig(
            model=self.depth_model,
            output=self.depth_output,
            quality=self.depth_quality,
            window=self.depth_window,
            post_upscale=self.depth_post_upscale and self.sr_enabled,
            sr_model=sr_model,
            sr_scale=self.sr_scale if self.sr_enabled else None,
            stereo_enabled=self.stereo_enabled,
            stereo_format=self.stereo_format,
            stereo_separation=self.stereo_separation,
            stereo_convergence=self.stereo_convergence,
            stereo_inpaint=self.stereo_inpaint,
        )

    # Fields that do NOT affect lossless segment-chunk content (final-encode / UX only).
    # Depth settings are excluded too: the depth pass is an independent output
    # generated after enhance, so toggling it must not invalidate GPU checkpoints.
    _NON_CONTENT_FIELDS = frozenset({
        "output_codec", "crf", "container", "audio_passthrough", "keep_workspace",
        "audio_output_format", "image_output_format", "image_quality",
        "hdr_enabled", "hdr_peak_nits",
        "audio_enhance_enabled", "audio_enhance_mode", "audio_denoise", "audio_source",
        "audio_sr_model", "audio_sr_steps", "audio_separator", "audio_overtone_variant", "audio_overtone_steps",
        # image-only Ideogram 4.6 edit: never affects the video pipeline's chunks
        "ideogram_enabled", "ideogram_prompt", "ideogram_variant", "ideogram_steps", "ideogram_seed",
        "ideogram_snapback", "ai_edit_model", "qwen_edit_guidance",
        "qwen_edit_angles_azimuth", "qwen_edit_angles_elevation", "qwen_edit_angles_distance",
        "qwen_edit_angles_strength",
        "deflicker_enabled", "deflicker_size", "grain_enabled", "grain_strength",
        "depth_enabled", "depth_model", "depth_output", "depth_quality",
        "depth_window", "depth_post_upscale",
        "stereo_enabled", "stereo_format", "stereo_separation", "stereo_convergence", "stereo_inpaint",
    })

    # -- temporal-stability helpers (optimized end-to-end flow) ----------------------

    def effective_stage_order(self) -> str:
        """Stage order actually used: the optimized flow always interpolates AFTER the upscale."""
        return "sr_first" if self.optimized_flow else self.stage_order

    def effective_preclean_filter(self) -> str | None:
        """FFmpeg decode filter for the pre-clean temporal denoise (hqdn3d), or None."""
        if not (self.optimized_flow or self.preclean_enabled):
            return None
        s = max(0.25, min(4.0, float(self.preclean_strength or 1.0)))
        return f"hqdn3d={1.5 * s:.2f}:{1.5 * s:.2f}:{6.0 * s:.2f}:{6.0 * s:.2f}"

    def effective_lanczos_blend(self) -> float:
        """Lanczos anchor blend for the upscale stage (0 = off, 0.20 in the optimized flow)."""
        b = float(self.sr_lanczos_blend or 0.0)
        if b <= 0.0 and self.optimized_flow:
            b = 0.20
        return max(0.0, min(0.45, b))

    def effective_post_filters(self) -> str:
        """FFmpeg -vf chain for the final encode: deflicker and/or film grain."""
        parts: list[str] = []
        if self.optimized_flow or self.deflicker_enabled:
            size = max(2, min(129, int(self.deflicker_size or 10)))
            parts.append(f"deflicker=mode=am:size={size}")
        if self.optimized_flow or self.grain_enabled:
            alls = max(0.0, min(20.0, float(self.grain_strength or 1.5))) * 10.0
            if alls >= 1.0:
                parts.append(f"noise=alls={alls:.0f}:allf=t+u")
        return ",".join(parts)

    def content_fingerprint(self) -> str:
        """Stable hash of every setting that affects lossless chunk content.

        New PipelineConfig fields are included automatically, so future stages
        (M3 upscale, M4 QA) invalidate checkpoints correctly without touching
        this code. Encode-only settings stay excluded on purpose: changing the
        final codec/CRF must not force a full re-run of the GPU stages.
        """
        import hashlib
        import json
        from dataclasses import fields as _dc_fields

        payload = {f.name: getattr(self, f.name) for f in _dc_fields(self) if f.name not in self._NON_CONTENT_FIELDS}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:32]


@dataclass
class StageContext:
    width: int
    height: int
    fps: str  # exact rational string for ffmpeg -r
    segment_index: int = 0
    start_frame: int = 0
    end_frame: int = 0
    settings: dict = field(default_factory=dict)
    # M4 QA ground-truth access (optional; default None keeps earlier stages unchanged).
    input_path: str | None = None  # source path so QA can decode proxy refs for detection
    expected_out_frames: int | None = None  # processed-frame count for this segment
    # M7 A3: FI slot ratio (num, den) when interpolation is enabled. QA uses it to mark
    # only truly synthesized frames as interpolated (source frame k lands on output slot
    # floor(k*num/den)); None -> legacy blanket flagging.
    fi_ratio: tuple[int, int] | None = None
    # M6 UI: ControlToken so stages poll pause/cancel per frame (mid-segment cancel).
    control: object | None = None


class Stage:
    """A pipeline stage transforms a frame iterator into another frame iterator."""

    name = "stage"

    def unload(self) -> None:  # noqa - overridden by stages whose runners hold CUDA tensors.
        """Release this stage's resident GPU models (called between stages and at job end)."""

    def process(self, frames: Iterator[np.ndarray], ctx: StageContext) -> Iterator[np.ndarray]:
        raise NotImplementedError

    def output_dims(self, ctx: StageContext) -> tuple[int, int]:
        """Output (width, height) for a context with the given input dims.

        Declarative so the orchestrator can compute final frame dimensions
        before encoding lossless chunks (stages are lazy iterators — dims
        cannot be read off the stream mid-run). Default: identity.
        """
        return (ctx.width, ctx.height)


class IdentityStage(Stage):
    """M1 placeholder: passes frames through unchanged (re-encode only)."""

    name = "identity"

    def process(self, frames, ctx):
        yield from frames


def _fps_to_float(fps: str) -> float:
    """Parse ffmpeg's rational fps string ('24/1', '30000/1001') to float."""
    if "/" in fps:
        num, den = fps.split("/")
        return float(num) / max(1e-9, float(den))
    return float(fps)


def _fps_to_str(fps: float) -> str:
    """Float fps -> ffmpeg rational string (exact for common rates like 59.94)."""
    from fractions import Fraction

    fr = Fraction(round(fps, 6)).limit_denominator(1000)
    if fr.denominator == 1:
        return str(fr.numerator)
    return f"{fr.numerator}/{fr.denominator}"


def build_stage_chain(cfg: PipelineConfig) -> list[Stage]:
    """Assemble the stage chain (design.md §3.1).

    Order: [widescreen] -> (interpolate -> upscale | upscale -> interpolate) ->
    [face restore] -> QA.  The default FI-first order is TAS-proven and
    speed-first: RIFE runs at source resolution, which is dramatically cheaper
    than at the upscaled target.  ``sr_first`` swaps the first two stages for
    maximum motion detail on live-action content.  Face restoration runs after
    the upscale stages (it wants the upscaled faces); QA always stays last so it
    sees the final frames and can compare against the original.
    """
    if cfg.stage_order not in ("fi_first", "sr_first"):
        raise ValueError(f"Unknown stage order: {cfg.stage_order!r} (expected 'fi_first' or 'sr_first')")
    order = cfg.effective_stage_order()
    if order != cfg.stage_order:
        log.info("Optimized flow: stage order %s -> %s (interpolation runs after the upscale)", cfg.stage_order, order)

    ws_cfg = cfg.widescreen_config()
    fi_cfg = cfg.interpolate_config()
    sr_cfg = cfg.upscale_config()
    face_cfg = cfg.face_config()
    qa_cfg = cfg.qa_config()

    stages: list[Stage] = []
    if ws_cfg is not None:
        from ..stages.widescreen.stage import WidescreenStage  # lazy: pulls cv2 deps

        stages.append(WidescreenStage(ws_cfg))

    def _fi():
        if fi_cfg is None:
            return None
        from ..stages.interpolate.stage import InterpolateStage  # lazy: pulls torch deps

        return InterpolateStage(fi_cfg)

    def _sr():
        if sr_cfg is None:
            return None
        from ..stages.upscale.stage import UpscaleStage  # lazy: pulls torch deps

        return UpscaleStage(sr_cfg)

    first, second = (_fi(), _sr()) if order == "fi_first" else (_sr(), _fi())
    for st in (first, second):
        if st is not None:
            stages.append(st)

    if face_cfg is not None:
        from ..stages.face.stage import FaceStage  # lazy: pulls cv2 and torch deps

        stages.append(FaceStage(face_cfg))

    if qa_cfg is not None:
        from ..stages.qa.stage import QAStage  # lazy: pulls cv2 deps

        stages.append(QAStage(qa_cfg))
    return stages or [IdentityStage()]


def stage_frame_counts(stages: list[Stage], n_src: int, fi_ratio: tuple[int, int] | None) -> list[int]:
    """Expected output frame count per stage for one segment (design.md §3.1).

    Only interpolation changes the frame count — de-duplication fills removed
    slots with copies so its net effect is zero; upscale and QA pass frames
    through unchanged. ``fi_ratio`` is ``(num, den)`` from InterpolateConfig.ratio()
    or None when FI is disabled (then every stage sees n_src).
    """
    counts: list[int] = []
    n = n_src
    for st in stages:
        if getattr(st, "name", "") == "interpolate" and fi_ratio is not None:
            num, den = fi_ratio
            n = estimate_output_frames(n, num, den)
        counts.append(n)
    return counts


def _throttled_frames(frames: Iterator[np.ndarray], every: int, on_frame: Callable[[int], None]) -> Iterator[np.ndarray]:
    i = 0
    for f in frames:
        if i % every == 0:
            on_frame(i)
        yield f
        i += 1


def _empty_cuda_cache() -> None:  # noqa - best-effort cleanup between pipeline stages and at job end.
    try:
        import torch as _torch   # app hard dependency; kept local for clarity
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:  # noqa - never fail a job over cache cleanup
        pass


def _counting_frames(
    frames: Iterator[np.ndarray], stage_name: str, expected_total: int, emit: Callable[[object], None]
) -> Iterator[np.ndarray]:
    """Count frames emitted by one stage and report throttled per-stage progress.

    M6 UI: the processing view shows a bar per pipeline stage (design.md §7.4).
    Every stage in the chain emits exactly `expected_total` frames for a segment
    (interpolation produces them, later stages pass them through), so each stage's
    counter is directly comparable.
    """
    i = 0
    total = max(1, expected_total)
    t0 = time.time()
    for f in frames:
        yield f
        i += 1
        if i % 30 == 0 or i >= total:
            elapsed = max(1e-9, time.time() - t0)
            rate = i / elapsed
            emit(
                StageProgress(
                    stage=stage_name,
                    frames_done=i,
                    frames_total=total,
                    fps=rate,
                    eta_s=max(0.0, (total - i) / rate) if rate > 0 else 0.0,
                )
            )




def _release_stages(stages: list[Stage]) -> None:
    """Release every stage's resident GPU models; cleanup must never fail a job."""
    for st in reversed(stages):   # free last-loaded first; order is not critical
        if hasattr(st, "unload"):
            try:  # noqa - cleanup must never fail a job
                st.unload()
            except Exception as exc:   # noqa
                log.warning("Unloading stage %s failed: %s", getattr(st, "name", st), exc)


def run_pipeline(
    job_id: str,
    input_path: str | Path,
    output_path: str | Path,
    cfg: PipelineConfig,
    emit: Callable[[object], None] | None = None,
    control: ControlToken | None = None,
) -> dict:
    """Run the full pipeline for one job. Returns a result summary dict.

    Dispatches on the input file kind: audio-only files (mp3/wav/flac/...) run the
    audio pipeline, images (png/jpg/webp/...) the single-image pipeline, everything
    else the video pipeline.
    """
    from ..stages.ingest import media_kind

    kind = media_kind(input_path)
    if kind == "audio":
        from .audio_pipeline import run_audio_pipeline

        return run_audio_pipeline(job_id, input_path, output_path, cfg, emit=emit, control=control)
    if kind == "image":
        from .image_pipeline import run_image_pipeline

        return run_image_pipeline(job_id, input_path, output_path, cfg, emit=emit, control=control)

    input_path, output_path = str(input_path), str(output_path)
    t_start = time.time()

    def _emit(ev):
        if emit is not None:
            ev.job_id = job_id
            emit(ev)

    control = control or ControlToken()
    _emit(JobStarted(input_path=input_path))

    info = probe(input_path)
    log.info(
        "Input: %s %dx%d @%sfps %d frames (%.1fs), audio=%s",
        Path(input_path).name, info.width, info.height, info.fps, info.num_frames, info.duration_s,
        [a["codec"] for a in info.audio_streams] or "none",
    )

    if cfg.scene_split:
        raw_segments = detect_scenes(input_path)
    else:
        raw_segments = [(0, info.num_frames)]
    segments = [Segment(i, s, e) for i, (s, e) in enumerate(raw_segments)]

    # Resume identity: same input file (path + size + mtime) AND same
    # content-affecting settings. Anything else discards stale chunks.
    st = Path(input_path).stat()
    fingerprint = hashlib.sha256(
        f"{input_path}|{st.st_size}|{st.st_mtime_ns}|{cfg.content_fingerprint()}".encode()
    ).hexdigest()[:32]

    store = CheckpointStore(workspaces_dir() / job_id)
    store.init_job(job_id, input_path, info.width, info.height, info.fps, segments, fingerprint=fingerprint)
    resumed_from = store.done_count
    if resumed_from:
        log.info("Resuming: %d/%d segment(s) already done.", resumed_from, len(segments))

    fi_cfg = cfg.interpolate_config()
    if fi_cfg is not None:
        src_fps_f = _fps_to_float(info.fps)
        out_fps_str = _fps_to_str(fi_cfg.output_fps(src_fps_f))
        num, den = fi_cfg.ratio(src_fps_f)
        log.info(
            "Interpolation enabled: %s -> output fps %s (ratio %d/%d)",
            cfg.fi_model, out_fps_str, num, den,
        )
    else:
        out_fps_str = info.fps
        num = den = 1

    stages = build_stage_chain(cfg)
    qa_stage = next((s for s in stages if getattr(s, "name", "") == "qa"), None)

    # Final frame dimensions: fold the declarative output_dims over the chain.
    # Also record each stage's output size — an intermediate stage's frames are
    # spooled to disk (bounded RAM) and read back at exactly that geometry.
    stage_dims: list[tuple[int, int]] = []
    out_w, out_h = info.width, info.height
    for st in stages:
        probe_ctx = StageContext(out_w, out_h, info.fps)
        out_w, out_h = st.output_dims(probe_ctx)
        stage_dims.append((out_w, out_h))
    if (out_w, out_h) != (info.width, info.height):
        log.info("Output resolution: %dx%d -> %dx%d", info.width, info.height, out_w, out_h)

    # Exact per-segment output frame counts: gap_plan slotting is deterministic
    # and de-duplication fills slots with copies, so the count never changes.
    seg_out_counts = [estimate_output_frames(seg.frame_count, num, den) for seg in segments]
    total_frames = sum(seg_out_counts)
    frames_done_global = 0

    preclean_vf = cfg.effective_preclean_filter()
    if preclean_vf:
        log.info("Optimized flow / pre-clean: decode filter %s", preclean_vf)
    spools: list[FrameSpool] = []  # per-segment intermediate-stage frame spools
    try:
        # Last stage whose generator was fully consumed. Persists ACROSS segments so that
        # at each segment boundary the previous segment's last-loaded GPU model is released
        # before this one's first stage loads (prevents e.g. GMFSS + SeedVR co-residency).
        finished: Stage | None = None
        for seg in segments:
            if store.is_done(seg.index):
                continue
            control.wait_if_paused()
            if control.cancelled:
                raise PipelineCancelled()

            t_seg = time.time()
            _emit(StageStarted(stage="process", total_frames=seg_out_counts[seg.index]))
            log.info("Segment %d/%d frames [%d:%d]", seg.index + 1, len(segments), seg.start_frame, seg.end_frame)

            raw = decode_frames(
                input_path, start_frame=seg.start_frame, count=seg.frame_count, vf=preclean_vf,
            )
            ctx = StageContext(
                info.width, info.height, info.fps, seg.index, seg.start_frame, seg.end_frame,
                input_path=input_path,
                expected_out_frames=seg_out_counts[seg.index],
                fi_ratio=(num, den) if fi_cfg is not None else None,
                control=control,
            )
            stream: Iterator[np.ndarray] = raw
            spools = []
            fi_ratio_seg: tuple[int, int] | None = (num, den) if fi_cfg is not None else None
            # Expected frames each stage yields for this segment (§3.1): fold every chain
            # prefix through ``stage_frame_counts`` so progress bars are comparable across
            # stages and orders; the last entry equals the segment's final output count.
            per_stage_counts: list[int] = [
                stage_frame_counts(stages[:i + 1], seg.frame_count, fi_ratio_seg)[-1]
                for i in range(len(stages))
            ]
            # Per-stage expected counts (design.md §3.1): with sr_first the upscale
            # stage sees source-res frame counts while interpolate/QA see the final count.
            # Free each finished stage's resident GPU models before loading the next one,
            # so consecutive pipeline stages (e.g. upscale then interpolate) never compete
            # for VRAM — e.g. SeedVR DiT (~6 GiB + VAE) followed by GMFSS/RIFE, or vice versa.
            # A single-stage chain keeps its runner resident across segments (``finished is st``
            # skips the release), so e.g. SeedVR is not reloaded (~20 s) for every segment;
            # only transitions between DIFFERENT pipeline stages and job end free them.
            for idx, st in enumerate(stages):
                if finished is not None and finished is not st:
                    try:  # noqa - cleanup must never fail a job
                        finished.unload()
                    except Exception as exc:   # noqa
                        log.warning("Unloading stage %s between stages failed: %s", getattr(finished, "name", finished), exc)
                    _empty_cuda_cache()      # flush torch allocator cache so freed VRAM is reusable immediately
                counted = _counting_frames(st.process(stream, ctx), st.name, per_stage_counts[idx], emit=_emit)
                if idx == len(stages) - 1:
                    # Last stage: stream straight into the lossless chunk encoder
                    # (no full-segment list in RAM).
                    stream = counted
                else:
                    # Intermediate stage: finish it eagerly so its GPU model can be
                    # released before the next stage loads, and hold its frames in a
                    # disk spool instead of a Python list (bounded RAM — see
                    # aive/core/frame_spool.py; a 600-frame 4K segment is ~15 GB).
                    sw, sh = stage_dims[idx]
                    spool = FrameSpool(
                        store.dir / "spool" / f"seg{seg.index:04d}_stage{idx:02d}.raw", sw, sh
                    )
                    spools.append(spool)
                    spool.write(counted)
                    stream = iter(spool)
                finished = st   # keep resident until the next stage transition or job end

            def _on_frame(i: int):
                nonlocal frames_done_global
                done = frames_done_global + i
                frac = done / total_frames if total_frames else 1.0
                elapsed = time.time() - t_start
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (total_frames - done) / rate if rate > 0 else 0.0
                _emit(StageProgress(stage="process", frames_done=done, frames_total=total_frames, fps=rate, eta_s=eta))

            seg_file = store.segment_file(seg.index)
            # Chunks carry the FINAL (post-stage) dimensions — e.g. upscaled.
            try:
                encode_lossless(_throttled_frames(stream, 30, _on_frame), seg_file, out_w, out_h, out_fps_str)
            finally:
                for sp in spools:
                    sp.close()
            frames_done_global += seg_out_counts[seg.index]
            store.mark_done(seg.index)
            _emit(StageFinished(stage="process", elapsed_s=time.time() - t_seg))



        _release_stages(stages)  # release every resident runner so VRAM is not held by this worker across jobs (e.g. SeedVR DiT ~6 GiB + VAE)

        _empty_cuda_cache()

        # Final assembly: concat lossless chunks -> encode with chosen preset + audio.
        control.wait_if_paused()
        if control.cancelled:
            raise PipelineCancelled()
        t_final = time.time()
        _emit(StageStarted(stage="encode", total_frames=total_frames))
        hdr_peak = cfg.hdr_peak_nits if cfg.hdr_enabled else None
        if hdr_peak is not None:
            log.info("Final encode: %s crf=%d HDR10 peak=%d nits (SDR -> HDR) -> %s",
                     cfg.output_codec, cfg.crf, hdr_peak, output_path)
        else:
            log.info("Final encode: %s crf=%d -> %s", cfg.output_codec, cfg.crf, output_path)
        audio_src = input_path if cfg.audio_passthrough else None
        if cfg.audio_source:
            audio_src = cfg.audio_source
        if cfg.audio_enhance_enabled:
            from ..stages.audio.enhance import AudioConfig, enhance_audio

            acfg = AudioConfig(
                enabled=True, mode=cfg.audio_enhance_mode, denoise=cfg.audio_denoise,
                source=cfg.audio_source, sr_model=cfg.audio_sr_model, sr_steps=cfg.audio_sr_steps,
                separator=cfg.audio_separator,
                overtone_variant=cfg.audio_overtone_variant, overtone_steps=cfg.audio_overtone_steps,
            )
            try:
                enhanced = enhance_audio(
                    acfg.source or input_path, store.dir / "audio_enhanced", acfg, container=cfg.container,
                    control=control,
                )
                if enhanced is not None:
                    audio_src = enhanced
            except Exception as exc:
                # FFmpeg modes never fail the job; the engine modes (Demucs + AudioSR) do,
                # so a missing engine or a failed separation is reported instead of silently
                # keeping the original track.
                from ..stages.audio.engine_audio import ENGINE_AUDIO_MODES

                if cfg.audio_enhance_mode in ENGINE_AUDIO_MODES:
                    raise
                log.warning("Audio enhancement failed (%s); keeping the original audio track.", exc)
        concat_encode(
            store.concat_list_file(),
            output_path,
            fps=out_fps_str,
            preset=cfg.output_codec,
            crf=cfg.crf,
            container=cfg.container,
            audio_src=audio_src,
            hdr_peak=hdr_peak,
            vf_extra=cfg.effective_post_filters(),
        )
        _emit(StageFinished(stage="encode", elapsed_s=time.time() - t_final))

    except PipelineCancelled:
        # Release any resident GPU models so VRAM isn't lingered into this worker
        # process across jobs (e.g. a SeedVR DiT left on the GPU).
        for sp in spools:
            sp.close()
        _release_stages(stages)
        if not cfg.keep_workspace:
            store.clear()  # no temp leftovers (chunks, enhanced-audio temp) after a cancel
        log.warning("Pipeline cancelled by user.")
        raise
    except Exception as exc:
        # Release any resident GPU models so VRAM isn't lingered into this worker
        # process across jobs (e.g. a SeedVR DiT left on the GPU by a failed segment).
        for sp in spools:
            sp.close()
        _release_stages(stages)
        if not cfg.keep_workspace:
            store.clear()  # no temp leftovers (chunks, enhanced-audio temp) after a failure
        log.warning("Unloading stages after pipeline error: %s", exc)
        _emit(ErrorEvent(message=str(exc)))
        raise

    # Depth map pass (M5): independent output generated after enhance completes.
    # A failure here never fails the job — the enhanced file is already written;
    # record the error in the result and surface it as a stage-scoped event.
    depth_result = None
    dcfg = cfg.depth_config()
    if dcfg is not None:
        from ..stages.depth.depth_pass import depth_output_path, run_depth_pass  # lazy: pulls cv2 deps

        try:
            depth_result = run_depth_pass(
                input_path,
                depth_output_path(output_path, dcfg.output),
                dcfg,
                info,
                scene_split=cfg.scene_split,
                emit=_emit,
                control=control,
            )
        except PipelineCancelled:
            if not cfg.keep_workspace:
                store.clear()
            log.warning("Depth pass cancelled by user (enhanced output is complete).")
            raise
        except Exception as exc:
            log.warning("Depth pass failed (enhanced output is unaffected): %s", exc)
            _emit(ErrorEvent(message=f"Depth map generation failed: {exc}", stage="depth"))
            depth_result = {"error": str(exc)}

    if not cfg.keep_workspace:
        store.clear()

    result = {
        "output_path": output_path,
        "elapsed_s": time.time() - t_start,
        "segments_total": len(segments),
        "resumed_from": resumed_from,
        "output_fps": out_fps_str,
        "hdr_peak_nits": hdr_peak,
        "output_frames": total_frames,
        "output_width": out_w,
        "output_height": out_h,
        "depth": depth_result,  # M5: depth pass summary (or {"error": ...})
        "report": None,  # M4 fills in the artifact report
        "report_files": None,  # M6 UI: exported report paths ({"json", "png"}) when QA ran
    }

    # Collect the artifact-QA report (M4) if a QA stage ran.
    report_dict = None
    if qa_stage is not None and getattr(qa_stage, "report", None) is not None:
        qa_stage.report.output_path = str(output_path)
        report_dict = qa_stage.report.to_dict()
        try:
            from ..stages.qa.report import save_report

            # Reports live in the persistent reports/ folder, not in the temp workspace
            # (the workspace is cleared at the end of every job).
            report_dir = reports_dir() / job_id
            report_dir.mkdir(parents=True, exist_ok=True)
            saved = save_report(qa_stage.report, report_dir, base_name="artifact-report")
            result["report_files"] = saved
            log.info("Artifact report written: %s", saved)
        except Exception as exc:  # never fail the job over a report export
            log.warning("Failed to write artifact report files: %s", exc)
    result["report"] = report_dict
    _emit(
        JobFinished(
            ok=True,
            output_path=output_path,
            elapsed_s=result["elapsed_s"],
            report=report_dict,
            report_files=result.get("report_files"),
        )
    )
    return result
