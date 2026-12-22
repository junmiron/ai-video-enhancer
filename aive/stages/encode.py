"""Frame encoding via FFmpeg stdin pipe, with audio muxing and codec presets."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np

from .ingest import find_ffmpeg, popen_hidden, probe_audio, run_hidden

log = logging.getLogger(__name__)


class CodecPreset:
    X265_10BIT_ANIME = "x265-10bit-anime"  # default (design.md D4)
    NVENC_HEVC_10BIT = "nvenc-hevc-10bit"  # fast option
    H264 = "h264"


# -- SDR -> HDR10 (inverse tone mapping) -------------------------------------
# Algorithmic conversion, the same method FFmpeg Forge uses: zscale maps SDR
# BT.709 to PQ BT.2020 with SDR white at 203 nits (ITU-R BT.2408), lutyuv expands
# highlights on the PQ luma (linear below 60% of SDR white, smooth quadratic rise
# to the chosen peak), then x265 writes HDR10 static metadata (mastering display
# + MaxCLL/MaxFALL).  No neural network involved.
HDR_PEAKS = (600, 1000, 1500, 2000, 4000)

_HDR_M1 = 0.1593017578125
_HDR_M2 = 78.84375
_HDR_C1 = 0.8359375
_HDR_C2 = 18.8515625
_HDR_C3 = 18.6875


def _hdr_num(v: float) -> str:
    return f"{v:.10g}"


def hdr_expansion_expr(peak: int) -> str:
    """lutyuv expression: 16-bit PQ luma in -> highlight-expanded PQ luma out."""
    k = 0.6
    p = max(1.0, peak / 203.0)
    return (
        f"st(0,pow(val/65535,{_hdr_num(1 / _HDR_M2)}));"
        f"st(1,10000*pow(max(ld(0)-{_hdr_num(_HDR_C1)},0)/({_hdr_num(_HDR_C2)}-{_hdr_num(_HDR_C3)}*ld(0)),{_hdr_num(1 / _HDR_M1)})/203);"
        f"st(2,if(gt(ld(1),{_hdr_num(k)}),pow((min(ld(1),1)-{_hdr_num(k)})/{_hdr_num(1 - k)},2),0));"
        f"st(3,ld(1)*(1+{_hdr_num(p - 1)}*ld(2))*203/10000);"
        f"st(4,pow(ld(3),{_hdr_num(_HDR_M1)}));"
        f"65535*pow(({_hdr_num(_HDR_C1)}+{_hdr_num(_HDR_C2)}*ld(4))/(1+{_hdr_num(_HDR_C3)}*ld(4)),{_hdr_num(_HDR_M2)})"
    )


def hdr_filter_chain(peak: int, rgb_input: bool = True) -> str:
    """FFmpeg -vf chain: SDR BT.709 -> PQ BT.2020 10-bit with highlight expansion.

    ``rgb_input`` selects the SDR RGB full-range input tags (the lossless FFV1
    chunks and rgb24 pipe input are RGB); pass False for YUV limited-range video.
    """
    tags = (
        "tin=iec61966-2-1:pin=bt709:min=bt709:rin=pc"
        if rgb_input
        else "tin=bt709:pin=bt709:min=bt709:rin=tv"
    )
    return (
        f"zscale={tags}:t=smpte2084:p=bt2020:m=bt2020nc:r=pc:npl=203,"
        f"format=yuv444p16le,lutyuv=y='{hdr_expansion_expr(peak)}',"
        f"zscale=r=tv,format=yuv420p10le"
    )


def hdr_video_args(preset: str, crf: int, peak: int) -> list[str]:
    """Encoder args for the HDR10 signal (10-bit, BT.2020 PQ tags, static metadata)."""
    if preset == CodecPreset.H264:
        raise ValueError("SDR -> HDR needs a 10-bit codec: use the H.265 10-bit preset.")
    args = list(video_args(preset, crf))
    fall = min(400, peak // 2)
    if preset == CodecPreset.X265_10BIT_ANIME:
        i = args.index("-x265-params")
        args[i + 1] = (
            args[i + 1]
            + ":hdr10=1:repeat-headers=1:hdr10-opt=1"
            + ":master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)"
            + f"L({peak * 10000},50):max-cll={peak},{fall}"
        )
    args += [
        "-color_primaries", "bt2020",
        "-color_trc", "smpte2084",
        "-colorspace", "bt2020nc",
        "-color_range", "tv",
    ]
    return args


def video_args(preset: str, crf: int) -> list[str]:
    if preset == CodecPreset.X265_10BIT_ANIME:
        return [
            "-c:v", "libx265",
            "-profile:v", "main10",
            "-pix_fmt", "yuv420p10le",
            "-crf", str(crf),
            "-preset", "slow",
            # x265 v4 removed the `anime`/`stillimage` tunes; emulate their intent
            # (flat colors, sharp line art, static scenes) with explicit params.
            # aq-mode=3 (variance-bias AQ per the x265 manual): measured +1.3 dB SSIM /
            # +1.24 dB PSNR at CRF 19 on flat-color anime content at identical encode
            # speed (+~11% size) — see docs/benchmarks.md, M7 A4.
            "-x265-params", "bframes=8:rc-lookahead=60:aq-mode=3",
        ]
    if preset == CodecPreset.NVENC_HEVC_10BIT:
        return [
            "-c:v", "hevc_nvenc",
            "-preset", "p7",
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
            # Without this, hevc_nvenc defaults to 8-bit when fed an 8-bit
            # source (e.g. rgb24 pipe input) and the output is yuv420p.
            "-pix_fmt", "yuv420p10le",
        ]
    if preset == CodecPreset.H264:
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow"]
    raise ValueError(f"Unknown codec preset: {preset}")


def encode_video(
    frames,
    out_path: str | Path,
    width: int,
    height: int,
    fps: str,
    preset: str = CodecPreset.X265_10BIT_ANIME,
    crf: int = 19,
    container: str = "mp4",
    audio_src: str | Path | None = None,
    pix_fmt_in: str = "rgb24",
    hdr_peak: int | None = None,
    vf_extra: str = "",
) -> Path:
    """Encode an iterable of HxWx3 uint8 frames to `out_path`.

    If `audio_src` is given and contains audio streams, they are muxed with
    passthrough (stream copy). Returns the output path.

    `hdr_peak` (nits) converts SDR -> HDR10 with that peak brightness (see
    :func:`hdr_filter_chain`); None keeps SDR.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = "." + container if not out_path.suffix else ""

    cmd = [find_ffmpeg(), "-v", "error", "-y"]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix_fmt_in, "-s", f"{width}x{height}", "-r", fps, "-i", "pipe:0"]

    audio_map: list[str] = []
    if audio_src is not None:
        streams = probe_audio(audio_src)
        if streams:
            cmd += ["-i", str(audio_src)]
            for a in streams:
                audio_map += ["-map", f"1:{a['index']}"]
            audio_map += ["-c:a", "copy"]

    if hdr_peak is not None:
        vf = hdr_filter_chain(hdr_peak, rgb_input=True) + (f",{vf_extra}" if vf_extra else "")
        cmd += ["-map", "0:v:0"] + audio_map + ["-vf", vf]
        cmd += hdr_video_args(preset, crf, hdr_peak)
    else:
        cmd += ["-map", "0:v:0"] + audio_map
        if vf_extra:
            cmd += ["-vf", vf_extra]
        cmd += video_args(preset, crf)
    if container == "mp4" and preset != CodecPreset.H264:
        # 10-bit HEVC in MP4 is fine on modern players; keep mp4 as requested.
        pass
    cmd += [str(out_path)]

    proc = popen_hidden(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            if not isinstance(frame, np.ndarray):
                frame = np.asarray(frame, dtype=np.uint8)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    finally:
        # If the frame stream raised (stage failure mid-segment), don't leave an
        # orphaned ffmpeg encoder running; close stdin so it can finalize and exit.
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except (BrokenPipeError, OSError):  # pragma: no cover - pipe already gone
            pass
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed (rc={rc}): {err[:3000]}")
    return out_path


def concat_encode(
    list_file: str | Path,
    out_path: str | Path,
    fps: str,
    preset: str = CodecPreset.X265_10BIT_ANIME,
    crf: int = 19,
    container: str = "mp4",
    audio_src: str | Path | None = None,
    hdr_peak: int | None = None,
    vf_extra: str = "",
) -> Path:
    """Assemble lossless segment chunks (concat demuxer list) into the final encode.

    ``hdr_peak`` (nits) converts the SDR frames to HDR10 with that peak brightness
    (see :func:`hdr_filter_chain`); None keeps SDR.  The lossless FFV1 chunks are
    RGB full-range, hence the RGB input tags in the chain.  ``vf_extra`` appends
    final-look filters (the optimized flow's deflicker / film grain).
    """
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file)]

    audio_map: list[str] = []
    if audio_src is not None:
        streams = probe_audio(audio_src)
        if streams:
            cmd += ["-i", str(audio_src)]
            for a in streams:
                audio_map += ["-map", f"1:{a['index']}"]
            audio_map += ["-c:a", "copy"]

    if hdr_peak is not None:
        vf = hdr_filter_chain(hdr_peak, rgb_input=True) + (f",{vf_extra}" if vf_extra else "")
        cmd += ["-map", "0:v:0"] + audio_map + ["-vf", vf]
        cmd += hdr_video_args(preset, crf, hdr_peak) + [str(out_path)]
    else:
        cmd += ["-map", "0:v:0"] + audio_map
        if vf_extra:
            cmd += ["-vf", vf_extra]
        cmd += video_args(preset, crf) + [str(out_path)]

    proc = run_hidden(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg concat encode failed (rc={proc.returncode}): {proc.stderr[:3000]}")
    return Path(out_path)


def encode_lossless(
    frames,
    out_path: str | Path,
    width: int,
    height: int,
    fps: str,
    pix_fmt_in: str = "rgb24",
) -> Path:
    """Encode frames to a lossless FFV1-in-MKV chunk (checkpoint store format)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", pix_fmt_in, "-s", f"{width}x{height}", "-r", fps, "-i", "pipe:0",
        "-c:v", "ffv1", "-level", "3", str(out_path),
    ]
    proc = popen_hidden(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            if not isinstance(frame, np.ndarray):
                frame = np.asarray(frame, dtype=np.uint8)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    finally:
        # If the frame stream raised (stage failure mid-segment), don't leave an
        # orphaned ffmpeg encoder running; close stdin so it can finalize and exit.
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except (BrokenPipeError, OSError):  # pragma: no cover - pipe already gone
            pass
    err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg lossless encode failed (rc={rc}): {err[:3000]}")
    return out_path


def stream_copy_passthrough(src: str | Path, out_path: str | Path) -> Path:
    """Fast sanity passthrough: remux without re-encoding (-c copy)."""
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-i", str(src), "-c", "copy", str(out_path)]
    proc = run_hidden(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg passthrough failed (rc={proc.returncode}): {proc.stderr[:3000]}")
    return Path(out_path)


# --------------------------------------------------------------- audio-only out

AUDIO_OUTPUT_FORMATS = ("m4a", "flac", "wav", "mp3", "opus")


def encode_audio(src: str | Path, out_path: str | Path, fmt: str = "m4a", bitrate_k: int = 256) -> Path:
    """Encode an audio source (any file with an audio stream) to an audio-only file."""
    fmt = (fmt or "m4a").lower()
    if fmt not in AUDIO_OUTPUT_FORMATS:
        raise ValueError(f"Unknown audio output format {fmt!r} (known: {', '.join(AUDIO_OUTPUT_FORMATS)})")
    codec = {
        "m4a": ["-c:a", "aac", "-b:a", f"{int(bitrate_k)}k"],
        "flac": ["-c:a", "flac", "-compression_level", "8"],
        "wav": ["-c:a", "pcm_s24le"],
        "mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
        "opus": ["-c:a", "libopus", "-b:a", "192k"],
    }[fmt]
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-i", str(src), "-vn", "-sn", "-dn", *codec, str(out_path)]
    proc = run_hidden(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio encode failed (rc={proc.returncode}): {proc.stderr[:3000]}")
    return Path(out_path)


# -------------------------------------------------------------------- images

IMAGE_OUTPUT_FORMATS = ("png", "jpeg", "webp")


def decode_image(path: str | Path) -> np.ndarray:
    """Decode an image to an RGB uint8 array (EXIF orientation applied)."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def encode_image(frame: np.ndarray, out_path: str | Path, fmt: str = "png", quality: int = 95) -> Path:
    """Save an RGB uint8 frame as PNG / JPEG / WebP."""
    from PIL import Image

    fmt = (fmt or "png").lower()
    if fmt not in IMAGE_OUTPUT_FORMATS:
        raise ValueError(f"Unknown image output format {fmt!r} (known: {', '.join(IMAGE_OUTPUT_FORMATS)})")
    img = Image.fromarray(np.ascontiguousarray(frame))
    q = max(1, min(100, int(quality)))
    if fmt == "jpeg":
        img.save(str(out_path), format="JPEG", quality=q, subsampling=0)
    elif fmt == "webp":
        img.save(str(out_path), format="WEBP", quality=q, method=4)
    else:
        img.save(str(out_path), format="PNG", compress_level=6)
    return Path(out_path)
