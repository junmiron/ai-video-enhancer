"""Preset definitions (design.md §7.2).

Presets drive all defaults; every field stays overridable in the settings panel.
A preset is a plain dict of :class:`aive.config.Settings` fields — applying one
overwrites exactly those fields and leaves everything else untouched, so a user's
tweaks survive switching presets for unrelated groups.

Pure data module: no Qt imports (usable from tests and the worker).
"""
from __future__ import annotations

PRESET_ORDER = ["anime", "live_action", "mixed", "optimized", "fast_preview"]

PRESETS: dict[str, dict] = {
    "anime": {
        "label": "Anime",
        "description": (
            "CUGAN-class upscale + RIFE interpolation tuned for 2D animation. "
            "The default choice for anime content."
        ),
        "fields": {
            # TAS-proven stage order: interpolate at source res (fast), then upscale.
            "stage_order": "fi_first",
            # Frame interpolation: 60 fps target, light de-duplication of held frames.
            "fi_enabled": True,
            "fi_model": "rife_425",
            "fi_target_fps": 60.0,
            "fi_multiplier": None,
            "fi_dedup_threshold": 0.01,
            # Upscale: the TAS workhorse (tiny, fast, anime-tuned).
            "sr_enabled": True,
            "sr_model": "shufflecugan_x2",
            "sr_scale": 2,
            # Artifact QA: full auto with AI repairs.
            "qa_enabled": True,
            "qa_mode": "auto",
            "qa_ai_repairs": True,
            # Depth: off by default; Limbo v2 is the anime-tuned model when enabled.
            "depth_enabled": False,
            "depth_model": "limbo_v2",
            # Output (design.md D4).
            "output_codec": "x265-10bit-anime",
            "crf": 19,
            "container": "mp4",
            "audio_passthrough": True,
        },
    },
    "live_action": {
        "label": "Live Action",
        "description": (
            "Real-ESRGAN upscale + RIFE interpolation for photographic content. "
            "Upscale runs before interpolation (design §3.1) for maximum motion "
            "detail; no anime de-duplication."
        ),
        "fields": {
            # Upscale first: RIFE at target resolution — slower, best motion fidelity.
            "stage_order": "sr_first",
            "fi_enabled": True,
            "fi_model": "rife_425",
            "fi_target_fps": 60.0,
            "fi_multiplier": None,
            "fi_dedup_threshold": 0.0,
            "sr_enabled": True,
            "sr_model": "realesrgan_x4plus",
            "sr_scale": 2,
            "qa_enabled": True,
            "qa_mode": "auto",
            "qa_ai_repairs": True,
            "depth_enabled": False,
            "depth_model": "depth_anything_v2_small",
            "output_codec": "x265-10bit-anime",
            "crf": 19,
            "container": "mp4",
            "audio_passthrough": True,
        },
    },
    "mixed": {
        "label": "Mixed / Unknown",
        "description": (
            "General-purpose: Real-ESRGAN upscale + 2× frame interpolation. "
            "Safe defaults when the content type is unclear."
        ),
        "fields": {
            "stage_order": "fi_first",
            "fi_enabled": True,
            "fi_model": "rife_425",
            "fi_target_fps": None,
            "fi_multiplier": 2,
            "fi_dedup_threshold": 0.0,
            "sr_enabled": True,
            "sr_model": "realesrgan_x4plus",
            "sr_scale": 2,
            "qa_enabled": True,
            "qa_mode": "auto",
            "qa_ai_repairs": True,
            "depth_enabled": False,
            "depth_model": "depth_anything_v2_small",
            "output_codec": "x265-10bit-anime",
            "crf": 19,
            "container": "mp4",
            "audio_passthrough": True,
        },
    },
    "optimized": {
        "label": "Optimized end-to-end",
        "description": (
            "Temporal-stability flow: gentle pre-clean (hqdn3d) at decode, temporally aware "
            "SeedVR2 x2 as a single pass, Lanczos anchor blend, deflicker, interpolation after "
            "the upscale, fine film grain and a high-bitrate H.265 10-bit encode. Individual "
            "pieces stay editable (and can be used without the flow)."
        ),
        "fields": {
            # Optimized flow: sr_first (FI after the upscale), preclean, anchor blend, deflicker, grain.
            "optimized_flow": True,
            "stage_order": "sr_first",
            "fi_enabled": True,
            "fi_model": "rife_425",
            "fi_target_fps": 60.0,
            "fi_multiplier": None,
            "fi_dedup_threshold": 0.0,
            # One 2x temporally-aware pass (SeedVR2) flickers less than chained 2x passes.
            "sr_enabled": True,
            "sr_model": "seedvr_anime",
            "sr_scale": 2,
            "sr_passes": [],
            "qa_enabled": True,
            "qa_mode": "auto",
            "qa_ai_repairs": False,
            # Face restoration, when enabled, uses the temporal-stable workflow.
            "face_temporal_flow": True,
            "face_temporal_smooth": 0.35,
            "face_anchor_blend": 0.15,
            "face_preclean": 1.0,
            "depth_enabled": False,
            "depth_model": "limbo_v2",
            "output_codec": "x265-10bit-anime",
            "crf": 17,
            "container": "mp4",
            "audio_passthrough": True,
            # Temporal-stability options (also available individually without the flow).
            "preclean_enabled": True,
            "preclean_strength": 1.0,
            "sr_lanczos_blend": 0.20,
            "deflicker_enabled": True,
            "deflicker_size": 10,
            "grain_enabled": True,
            "grain_strength": 1.5,
        },
    },
    "video_old_tv": {
        "label": "Old TV / VHS series",
        "description": (
            "Old TV / VHS footage: gentle pre-clean at decode, temporally aware SeedVR2 x2 "
            "single pass, anchor blend, deflicker, RIFE to 60 fps after the upscale, film "
            "grain, H.265 10-bit CRF 18 and audio denoise to 48 kHz."
        ),
        "fields": {
            "optimized_flow": True,
            "stage_order": "sr_first",
            "fi_enabled": True,
            "fi_model": "rife_425",
            "fi_target_fps": 60.0,
            "fi_multiplier": None,
            "fi_dedup_threshold": 0.0,
            "sr_enabled": True,
            "sr_model": "seedvr_anime",
            "sr_scale": 2,
            "sr_passes": [],
            "qa_enabled": True,
            "qa_mode": "auto",
            "qa_ai_repairs": False,
            "face_temporal_flow": True,
            "face_temporal_smooth": 0.35,
            "face_anchor_blend": 0.15,
            "face_preclean": 1.0,
            "depth_enabled": False,
            "output_codec": "x265-10bit-anime",
            "crf": 18,
            "container": "mp4",
            "audio_passthrough": True,
            "audio_enhance_enabled": True,
            "audio_enhance_mode": "denoise_upsample48k",
            "audio_denoise": "rnnoise_sh",
            "preclean_enabled": True,
            "preclean_strength": 1.0,
            "sr_lanczos_blend": 0.20,
            "deflicker_enabled": True,
            "deflicker_size": 10,
            "grain_enabled": True,
            "grain_strength": 1.5,
        },
    },
    "video_home": {
        "label": "Home video",
        "description": (
            "Home / family footage: Real-ESRGAN upscale before interpolation, RIFE to "
            "60 fps, artifact QA with repairs, H.265 10-bit CRF 19 and audio denoise to 48 kHz."
        ),
        "fields": {
            "optimized_flow": False,
            "stage_order": "sr_first",
            "fi_enabled": True,
            "fi_model": "rife_425",
            "fi_target_fps": 60.0,
            "fi_multiplier": None,
            "fi_dedup_threshold": 0.0,
            "sr_enabled": True,
            "sr_model": "realesrgan_x4plus",
            "sr_scale": 2,
            "sr_passes": [],
            "qa_enabled": True,
            "qa_mode": "auto",
            "qa_ai_repairs": True,
            "depth_enabled": False,
            "output_codec": "x265-10bit-anime",
            "crf": 19,
            "container": "mp4",
            "audio_passthrough": True,
            "audio_enhance_enabled": True,
            "audio_enhance_mode": "denoise_upsample48k",
            "audio_denoise": "rnnoise_mp",
        },
    },
    # -- audio-only templates (Audio tab) -------------------------------------------
    "audio_speech": {
        "label": "Speech / voice cleanup",
        "description": "RNNoise speech denoise + 48 kHz resample, AAC 256k m4a. Fast (FFmpeg only).",
        "fields": {
            "audio_enhance_enabled": True,
            "audio_enhance_mode": "denoise_upsample48k",
            "audio_denoise": "rnnoise_sh",
            "audio_output_format": "m4a",
        },
    },
    "audio_music": {
        "label": "Music restore (stems + AudioSR)",
        "description": "Demucs stems, AudioSR super-resolution on the music stems, remix at 48 kHz. Slow (engine).",
        "fields": {
            "audio_enhance_enabled": True,
            "audio_enhance_mode": "separate_sr_remix",
            "audio_sr_model": "basic",
            "audio_sr_steps": 50,
            "audio_separator": "demucs",
            "audio_output_format": "m4a",
        },
    },
    "audio_loudness": {
        "label": "Loudness / format only",
        "description": "EBU R128 loudness normalisation (loudnorm) + 48 kHz, AAC 256k m4a.",
        "fields": {
            "audio_enhance_enabled": True,
            "audio_enhance_mode": "loudnorm",
            "audio_output_format": "m4a",
        },
    },
    # -- image templates (Image tab) -------------------------------------------------
    "image_anime": {
        "label": "Anime image x2",
        "description": "ShuffleCUGAN x2 upscale of a single illustration / anime frame, PNG output.",
        "fields": {
            "sr_enabled": True,
            "sr_model": "shufflecugan_x2",
            "sr_scale": 2,
            "sr_passes": [],
            "sdxl_hires_enabled": False,
            "qa_enabled": False,
            "face_enabled": False,
            "widescreen_enabled": False,
            "image_output_format": "png",
            "image_quality": 95,
        },
    },
    "image_photo": {
        "label": "Photo restore x4",
        "description": "Real-ESRGAN x4 upscale of a photo, PNG output.",
        "fields": {
            "sr_enabled": True,
            "sr_model": "realesrgan_x4plus",
            "sr_scale": 4,
            "sr_passes": [],
            "sdxl_hires_enabled": False,
            "qa_enabled": False,
            "face_enabled": False,
            "widescreen_enabled": False,
            "image_output_format": "png",
            "image_quality": 95,
        },
    },
    "image_old_photo": {
        "label": "Old photo (face + denoise)",
        "description": "Real-ESRGAN x4, CodeFormer face restoration (fidelity 0.80) and a light pre-clean, PNG output.",
        "fields": {
            "sr_enabled": True,
            "sr_model": "realesrgan_x4plus",
            "sr_scale": 4,
            "sr_passes": [],
            "sdxl_hires_enabled": False,
            "face_enabled": True,
            "face_model": "codeformer",
            "face_fidelity": 0.80,
            "face_temporal_flow": False,
            "preclean_enabled": True,
            "preclean_strength": 0.5,
            "qa_enabled": False,
            "widescreen_enabled": False,
            "image_output_format": "png",
            "image_quality": 95,
        },
    },
    "image_detail": {
        "label": "AI detail pass (SDXL HiRes Fix 1×)",
        "description": "Tiled SDXL img2img at low denoise (0.30) at the same resolution: adds texture without changing size.",
        "fields": {
            "sr_enabled": False,
            "sdxl_hires_enabled": True,
            "sdxl_hires_scale": 1,
            "sdxl_denoise": 0.30,
            "sdxl_steps": 25,
            "sdxl_tile": 1024,
            "sdxl_overlap": 128,
            "qa_enabled": False,
            "face_enabled": False,
            "widescreen_enabled": False,
            "image_output_format": "png",
            "image_quality": 95,
        },
    },
    "fast_preview": {
        "label": "Fast Preview",
        "description": (
            "Quick test run: no interpolation, fast CUGAN upscale, detect-only QA "
            "(report without repairs) and NVENC encoding. Use it to check the "
            "pipeline on a clip before committing to a long job."
        ),
        "fields": {
            # FI is off here, so stage order has no effect; keep the fast default.
            "stage_order": "fi_first",
            "fi_enabled": False,
            "fi_model": "rife_425",
            "fi_target_fps": None,
            "fi_multiplier": 2,
            "fi_dedup_threshold": 0.0,
            "sr_enabled": True,
            "sr_model": "shufflecugan_x2",
            "sr_scale": 2,
            "qa_enabled": True,
            "qa_mode": "detect_only",
            "qa_ai_repairs": False,
            "depth_enabled": False,
            "depth_model": "limbo_v2",
            "output_codec": "nvenc-hevc-10bit",
            "crf": 23,
            "container": "mp4",
            "audio_passthrough": True,
        },
    },
}


#: Home workspace template cards per media tab (preset keys, in display order).
TEMPLATE_SETS: dict[str, list[str]] = {
    "video": ["anime", "video_old_tv", "video_home", "live_action", "optimized", "fast_preview"],
    "audio": ["audio_speech", "audio_music", "audio_loudness"],
    "image": ["image_anime", "image_photo", "image_old_photo", "image_detail"],
}


def template_keys(kind: str) -> list[str]:
    """Template (preset) keys for a media tab: 'video' | 'audio' | 'image'."""
    return list(TEMPLATE_SETS.get(kind, []))


def preset_keys() -> list[str]:
    return list(PRESET_ORDER)


def apply_preset(settings_dict: dict, preset_key: str) -> dict:
    """Return a copy of `settings_dict` with the preset's fields applied.

    Accepts/returns plain dicts (asdict(Settings)) so this stays Qt-free and
    trivially testable; unknown preset keys raise KeyError.
    """
    if preset_key not in PRESETS:
        raise KeyError(f"Unknown preset '{preset_key}'. Known: {PRESET_ORDER}")
    out = dict(settings_dict)
    out.update(PRESETS[preset_key]["fields"])
    return out


def default_models_for(preset_key: str, settings_dict: dict | None = None) -> list[str]:
    """Registry names the first-run 'Get started' download should fetch.

    The preset's SR + FI models; depth model only when depth generation is on in
    `settings_dict` (defaults to off). Restore-model weights (SCUNet / deepDeband-f)
    auto-download on first use inside the QA stage, so they are not pre-fetched.
    """
    s = dict(settings_dict or {})
    s.update(PRESETS[preset_key]["fields"])
    names: list[str] = []
    if s.get("sr_enabled"):
        names.append(s["sr_model"])
    if s.get("fi_enabled"):
        names.append(s["fi_model"])
    if s.get("depth_enabled"):
        names.append(s["depth_model"])
    # De-duplicate, keep order.
    seen: set[str] = set()
    return [n for n in names if not (n in seen or seen.add(n))]
