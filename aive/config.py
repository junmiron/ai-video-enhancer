"""Application configuration: paths, settings persistence."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_NAME = "ai-video-enhancer"
APP_DISPLAY = "AI Video Enhancer"


def _appdata_dir() -> Path:
    """Settings / workspaces: %APPDATA% on Windows, $XDG_CONFIG_HOME (~/.config) elsewhere."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home())
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_NAME


def _localappdata_dir() -> Path:
    """Caches / models / engines: %LOCALAPPDATA% on Windows, $XDG_DATA_HOME (~/.local/share)."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


@dataclass
class Settings:
    """User-facing settings (persisted as JSON in %APPDATA%)."""

    # Output encoding (design.md D4: H.265 anime profile, 10-bit default)
    output_codec: str = "x265-10bit-anime"  # x265-10bit-anime | nvenc-hevc-10bit | h264
    crf: int = 19
    container: str = "mp4"  # mp4 | mkv
    # Audio-only jobs (Audio tab): output format + image jobs (Image tab): format / quality
    audio_output_format: str = "m4a"  # m4a | flac | wav | mp3 | opus
    image_output_format: str = "png"  # png | jpeg | webp
    image_quality: int = 95  # JPEG / WebP quality (1..100)
    audio_passthrough: bool = True

    # SDR -> HDR10 (algorithmic inverse tone mapping, the FFmpeg Forge method:
    # zscale PQ/BT.2020 + lutyuv highlight expansion + x265 HDR10 metadata).
    hdr_enabled: bool = False
    hdr_peak_nits: int = 1000  # 600 | 1000 | 1500 | 2000 | 4000

    # Audio enhancement (FFmpeg filter pass on the audio track; aive/stages/audio)
    audio_enhance_enabled: bool = False
    audio_enhance_mode: str = "denoise"  # denoise | upsample48k | denoise_upsample48k | loudnorm
    audio_denoise: str = "rnnoise_sh"  # rnnoise_sh | rnnoise_mp | afftdn
    audio_source: str | None = None  # external audio file instead of the video's own track
    audio_sr_model: str = "basic"  # AudioSR checkpoint for the separate_sr_* modes: basic | speech | none
    audio_sr_steps: int = 50  # AudioSR DDIM steps
    audio_separator: str = "demucs"  # demucs | deformer_m | deformer_s | deformer_paper | deformer_paper_adv
    audio_overtone_variant: str = "base"  # overtone mode: base | small
    audio_overtone_steps: int = 2  # overtone mode: flow-matching steps (2 = default)

    # Pipeline behavior
    scene_split: bool = True
    keep_workspace: bool = False  # keep FFV1 segment chunks after success
    # Stage order (design.md §3.1): fi_first = TAS-proven interpolate->upscale (fast);
    # sr_first = upscale->interpolate for max motion detail (RIFE at target res; slower).
    stage_order: str = "fi_first"  # fi_first | sr_first

    # Frame interpolation (M2)
    fi_enabled: bool = False
    fi_model: str = "rife_425"  # registry name (heavy/lite variants arrive with M2.x)
    fi_target_fps: float | None = None  # e.g. 60.0 — wins over multiplier when set
    fi_multiplier: int | None = None  # e.g. 2, 3, 4 — used when target fps is unset
    fi_dedup_threshold: float = 0.0  # mean abs diff in [0,1]; 0 disables de-duplication

    # Super-resolution (M3 & Multi-pass)
    sr_enabled: bool = False
    sr_model: str = "shufflecugan_x2"  # registry name (task=sr)
    sr_scale: int | None = None  # target output scale; None -> model's native scale
    sr_passes: list = field(default_factory=list)  # list of {"model": str, "scale": int} for staged multi-pass SR
    # Temporal stability / optimized end-to-end flow (preclean -> temporal SR -> anchor blend -> FI -> deflicker/grain)
    optimized_flow: bool = False  # end-to-end optimized flow: sr_first + preclean + anchor blend + deflicker + grain
    preclean_enabled: bool = False  # FFmpeg hqdn3d temporal+spatial denoise at decode (before any upscale)
    preclean_strength: float = 1.0  # 0.25 gentle .. 2.0 stronger (scales hqdn3d)
    deflicker_enabled: bool = False  # FFmpeg deflicker on the final encode
    deflicker_size: int = 10  # deflicker window in frames (2..129)
    sr_lanczos_blend: float = 0.0  # 0..0.4: blend the SR output with the Lanczos-upscaled input (anchor static elements)
    grain_enabled: bool = False  # FFmpeg noise film grain at the final encode (masks residual micro-flicker)
    grain_strength: float = 1.5  # percent luminance grain (FFmpeg noise alls = strength * 10)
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
    ltx_scale: int = 2  # 1 = detail only (same size; refined at 2x, then Lanczos down), 2 = x2
    # Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev) AI image edit — Image-tab jobs only; runs
    # BEFORE upscale/face. Weights are gated on Hugging Face (hf auth login) + non-commercial licence.
    ideogram_enabled: bool = False
    ideogram_prompt: str = ""  # edit instruction, e.g. "make the sky a sunset, keep everything else the same"
    ideogram_variant: str = "fp8"  # fp8 (21 GB download, default) | nf4 (14 GB, lowest VRAM)
    ideogram_steps: int = 12  # shared AI-edit Steps: Ideogram's V4_6_TURBO_12 preset (12) / Qwen's 40
    ideogram_seed: int = 0
    ideogram_snapback: bool = True  # Ideogram only: restore the pixels the edit did not change from the input
    # AI image edit engine selector (Image tab; the group is the former "Ideogram 4.6 AI edit"):
    # "ideogram" = Ideogram 4.6 dev (gated weights, non-commercial licence, 12 steps),
    # "qwen" = Qwen-Image-Edit-2511 (Apache-2.0, 20B MMDiT, NF4 transformer, 40 steps, true CFG 4.0),
    # "qwen_angles" = Qwen-Image-Edit-2511 + fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA
    # (96 camera poses: the prompt is "<sks> <azimuth> <elevation> <distance>" from the fields below)
    ai_edit_model: str = "ideogram"
    qwen_edit_guidance: float = 4.0  # Qwen-Image-Edit true_cfg_scale (the model card's value)
    qwen_edit_angles_azimuth: str = "front view"
    qwen_edit_angles_elevation: str = "eye-level shot"
    qwen_edit_angles_distance: str = "medium shot"
    qwen_edit_angles_strength: float = 0.9  # LoRA strength (the card: 0.8-1.0, start with 0.9)

    # Artifact QA / restore (M4) — design.md §4.4 user controls
    qa_enabled: bool = True
    qa_mode: str = "auto"  # auto | detect_only | manual
    qa_proxy_height: int = 720  # detector resolution target (§4.5 proxy-first)
    qa_window_size: int = 7  # temporal window for detectors/repairs (kept odd)
    qa_min_severity: float = 0.15  # record a finding only at/above this severity
    # Per-artifact sensitivity in [0,1] — the design.md §4.4 sliders (M6 UI).
    qa_sens_flicker: float = 0.5
    qa_sens_ghosting: float = 0.5
    qa_sens_banding: float = 0.5
    qa_sens_halo: float = 0.5
    qa_sens_lineart: float = 0.5
    qa_sens_color_drift: float = 0.5
    qa_sens_regression: float = 0.5
    # Manual mode (design.md §4.4): which artifact types are active.
    qa_manual_artifacts: list = field(
        default_factory=lambda: [
            "flicker", "ghosting", "banding", "halo", "lineart", "color_drift", "regression",
        ]
    )
    qa_ai_repairs: bool = True  # AI-model repairs (SCUNet / deepDeband-f); CV fallback when off/unavailable
    qa_show_report: bool = True  # UI flag (M6): jump to the report view when a job finishes

    # Widescreen aspect-ratio expansion
    widescreen_enabled: bool = False
    widescreen_target_aspect: str = "16:9"  # 16:9 | 21:9 | custom
    widescreen_mode: str = "anamorphic_smart"  # anamorphic_smart | ambient_fill | generative_outpaint
    widescreen_center_safe: float = 0.60
    widescreen_blur: int = 45
    # ltx_outpaint mode (LTX-2.5 22B + In-Outpainting IC-LoRA through WanGP)
    widescreen_outpaint_resolution: str = "auto"  # auto | 1280x704 | 1536x640 | ...
    widescreen_outpaint_prompt: str = ""  # optional prompt for the generated wings
    widescreen_outpaint_seed: int = 42
    # ideogram_outpaint mode (image-only: Ideogram 4.6 + ausboss/Ideogram-4.6-Dev-Outpaint-LoRA)
    widescreen_outpaint_strength: float = 0.5  # Outpaint LoRA strength (0.5 recommended, 1.0 also works)

    # Face restoration (codeformer | gfp_transformer — see aive/stages/face/models.py)
    face_enabled: bool = False
    face_model: str = "codeformer"
    face_fidelity: float = 0.90  # restoration strength: 1.0 = full model output, lower blends toward the input
    face_detection_threshold: float = 0.50
    # Temporal-stability workflow for face restoration (off = classic per-frame restore)
    face_temporal_flow: bool = False  # master switch: temporal pre-clean + anchor blend + temporal smooth
    face_temporal_smooth: float = 0.35  # 0..0.85: blend of the restored face with the previous frame's (same face)
    face_anchor_blend: float = 0.15  # 0..0.40: blend of the restored face with the un-restored aligned crop
    face_preclean: float = 1.0  # 0..2: temporal pre-clean of the aligned face crop before restoration

    # Depth map pass (M5) & 2D-to-3D Stereoscopy — independent output generated after enhance
    depth_enabled: bool = False
    depth_model: str = "depth_anything_3_small"  # registry name (task=depth): depth_anything_3_small | limbo_v2 | ...
    depth_output: str = "mp4_10bit"  # mp4_10bit | png16
    depth_quality: str = "high"  # per-frame models only: high | medium | low
    depth_window: int = 8  # streaming models: 4 | 8 | 16 | 32 (TAS default is 32)
    depth_post_upscale: bool = False  # advanced: run frames through the SR runner first
    stereo_enabled: bool = False
    stereo_format: str = "half_sbs"  # half_sbs | full_sbs | anaglyph_red_cyan | half_ou | full_ou
    stereo_separation: float = 0.02
    stereo_convergence: float = 0.5
    stereo_inpaint: str = "fast"

    # Hardware acceleration / inference backend preference:
    # "auto" (TensorRT > CUDA), "tensorrt", "cuda", "onnx" (SR frame models only)
    inference_backend: str = "auto"

    log_level: str = "INFO"


DEFAULTS: dict = asdict(Settings())


def data_dir() -> Path:
    p = _appdata_dir()
    try:
        p.mkdir(parents=True, exist_ok=True)
        # Test writability
        test_dir = p / ".write_test"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_dir.rmdir()
    except (PermissionError, OSError):
        import tempfile

        p = Path(tempfile.gettempdir()) / APP_NAME
        try:
            p.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError):
            pass
    return p


def model_cache_dir() -> Path:
    p = _localappdata_dir() / "models"
    try:
        p.mkdir(parents=True, exist_ok=True)
        test_dir = p / ".write_test"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_dir.rmdir()
    except (PermissionError, OSError):
        p = data_dir() / "models"
        try:
            p.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError):
            pass
    return p


def workspaces_dir() -> Path:
    p = data_dir() / "workspaces"
    try:
        p.mkdir(parents=True, exist_ok=True)
        test_dir = p / ".write_test"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_dir.rmdir()
    except (PermissionError, OSError):
        import tempfile

        p = Path(tempfile.gettempdir()) / APP_NAME / "workspaces"
        try:
            p.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError):
            pass
    return p


def reports_dir() -> Path:
    """Persistent artifact-report exports (small json/png files; NOT a temp workspace)."""
    p = data_dir() / "reports"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError):
        pass
    return p


def safe_rmtree(path: str | os.PathLike, retries: int = 4, delay: float = 0.3) -> bool:
    """shutil.rmtree that retries (Windows keeps files locked briefly after an engine exits)."""
    import shutil
    import time

    p = Path(path)
    for attempt in range(max(1, retries)):
        if not p.exists():
            return True
        shutil.rmtree(p, ignore_errors=True)
        if not p.exists():
            return True
        if attempt + 1 < retries:
            time.sleep(delay)
    return not p.exists()


def purge_workspaces(keep: bool = False, min_age_s: float = 0.0) -> int:
    """Delete leftover job workspaces (temp chunks, enhanced-audio temp). Returns how many.

    Called at app start-up to clear folders left behind by killed / crashed runs. A folder is
    kept while the ``keep_workspace`` setting is on, and when it was touched less than
    ``min_age_s`` seconds ago (another instance may still be using it).
    """
    import time

    if keep:
        return 0
    root = workspaces_dir()
    removed = 0
    now = time.time()
    try:
        children = list(root.iterdir())
    except OSError:
        return 0
    for child in children:
        if child.name == ".write_test":
            continue
        try:
            age = now - child.stat().st_mtime
        except OSError:
            continue
        if age < min_age_s:
            continue
        if child.is_dir():
            if safe_rmtree(child):
                removed += 1
        else:
            try:
                child.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def _settings_path(path: str | os.PathLike | None = None) -> Path:
    if path is not None:
        return Path(path)
    return data_dir() / "settings.json"


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    p = _settings_path(path)
    merged = dict(DEFAULTS)
    if p.exists():
        try:
            stored = json.loads(p.read_text(encoding="utf-8"))
            known = {f.name for f in fields(Settings)}
            merged.update({k: v for k, v in stored.items() if k in known})
        except (json.JSONDecodeError, OSError):
            pass  # fall back to defaults on corrupt file
    return Settings(**merged)


def save_settings(settings: Settings, path: str | os.PathLike | None = None) -> Path:
    p = _settings_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    return p
