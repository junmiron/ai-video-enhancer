#!/usr/bin/env python
"""Frame-streaming adapter for the heavy video-SR engines (RelayVSR, VOSR 2.0,
Kandinsky-6-SR).

Runs inside the engine's own venv (``engines/venv_<engine>/Scripts/python.exe``)
with the engine's code folder as the working directory.  The app starts one
process per pass and talks to it over stdin/stdout with a tiny framed protocol:

    stdin : [u32 LE size][payload]
            size == W*H*3      -> one RGB24 input frame
            size == 0          -> end of stream (flush remaining frames)
            size == 0xFFFFFFFF -> quit
    stdout: [u32 LE size][payload]
            size == OW*OH*3    -> one RGB24 output frame
            size == 0          -> end of stream (every frame of the stream emitted)

stderr is free-form progress text (the app logs it).

Engines
-------
  relayvsr   RelayVSR 4x collaborative streaming (Wan keyframes + Flash decoder).
             Outputs frames as soon as they are decoded; x1/x2/x3 resize the 4x
             result down.
  vosr       VOSR 2.0 one-step DiT (stateless per frame, x1 / x2).
  kandinsky  Kandinsky-6-SR (x2 / x2.25 / x4); clips of L frames with an
             overlap cross-fade.
  sdxl       SDXL "HiRes Fix": Lanczos xN then tiled img2img at low denoise
             (Ultimate SD Upscale style) — a detail/texture pass for a
             pre-upscaled image, per frame.

Written for this project against the engines' public Python APIs; the engines
themselves stay in their own folders and licences (Apache-2.0 / MIT).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

END = 0
QUIT = 0xFFFFFFFF


def log(msg: str) -> None:
    sys.stderr.write(f"[engine] {msg}\n")
    sys.stderr.flush()


class FramedIO:
    """Framed stdin/stdout channel with the app (see module docstring)."""

    def __init__(self) -> None:
        self.inp = sys.stdin.buffer
        self.out = sys.stdout.buffer

    def _read_exact(self, n: int) -> bytes | None:
        chunks = []
        got = 0
        while got < n:
            part = self.inp.read(n - got)
            if not part:
                return None
            chunks.append(part)
            got += len(part)
        return b"".join(chunks)

    def read_msg(self) -> bytes | int:
        """Return frame bytes, END (0) or QUIT."""
        hdr = self._read_exact(4)
        if hdr is None:
            return QUIT
        (size,) = struct.unpack("<I", hdr)
        if size in (END, QUIT):
            return size
        data = self._read_exact(size)
        if data is None:
            return QUIT
        return data

    def write_frame(self, payload: bytes) -> None:
        self.out.write(struct.pack("<I", len(payload)))
        self.out.write(payload)

    def write_end(self) -> None:
        self.out.write(struct.pack("<I", END))
        self.out.flush()


# ---------------------------------------------------------------------------
# RelayVSR
# ---------------------------------------------------------------------------


def _install_triton_stub() -> None:
    """Minimal ``triton`` stand-in so RelayVSR's modules import without Triton.

    Only the names touched at import time exist; the Triton kernels themselves are
    replaced by exact PyTorch attention below (see ``_sdpa_spatial_attention``).
    """
    import types

    def _jit(fn=None, **kwargs):
        return fn if fn is not None else (lambda f: f)

    tri = types.ModuleType("triton")
    tri.jit = _jit
    tri.cdiv = lambda a, b: -(-a // b)
    tri.next_power_of_2 = lambda n: 1 << max(0, int(n - 1).bit_length())

    class _Lang(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return object

    tri.language = _Lang("triton.language")
    sys.modules["triton"] = tri
    sys.modules["triton.language"] = tri.language


def _sdpa_spatial_attention(query, key, value, spec):
    """Exact PyTorch attention for RelayVSR's Wan spatial attention.

    Same mask as the engine's ``SpatialAttentionSpec.mask_mod`` (causal within the
    temporal window, local spatial window); query rows are processed in bands so
    the boolean mask stays small even at 4x output resolutions.
    """
    import torch
    import torch.nn.functional as F

    b, n, heads, dim = query.shape
    hh, ww = spec.height, spec.width
    span = hh * ww
    key_frames = spec.frames if spec.key_frames is None else spec.key_frames
    mask_mod = spec.mask_mod()
    dev = query.device
    out = torch.empty_like(query)
    band = max(1, 1024 // max(1, ww))
    for f in range(spec.frames):
        qt = f + spec.query_frame_offset
        kfs = [
            kf
            for kf in range(key_frames)
            if kf + spec.key_frame_offset <= qt and kf + spec.key_frame_offset > qt - spec.temporal_window
        ]
        for y0 in range(0, hh, band):
            y1 = min(hh, y0 + band)
            qidx = torch.arange(f * span + y0 * ww, f * span + y1 * ww, device=dev)
            if not kfs:
                out[:, qidx] = 0
                continue
            kidx = torch.cat([torch.arange(kf * span, (kf + 1) * span, device=dev) for kf in kfs])
            m = mask_mod(0, 0, qidx[:, None], kidx[None, :])
            o = F.scaled_dot_product_attention(
                query[:, qidx].transpose(1, 2),
                key[:, kidx].transpose(1, 2),
                value[:, kidx].transpose(1, 2),
                attn_mask=m[None, None],
            )
            out[:, qidx] = o.transpose(1, 2).to(out.dtype)
    return torch.nan_to_num(out)


def run_relayvsr(a, io: FramedIO) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F

    app = os.getcwd()
    sys.path.insert(0, app)
    try:
        import triton  # noqa: F401

        has_triton = True
    except Exception:
        has_triton = False
        _install_triton_stub()

    import refvsr_inference.models.flash.model as flash_model
    import refvsr_inference.models.wan.transformer as wan_tf
    from refvsr_inference.checkpoints import load_checkpoints
    from refvsr_inference.models.wan.sampling import WanVSRPipeline
    from refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame

    if not has_triton:
        wan_tf.spatial_attention = _sdpa_spatial_attention
        orig_local = flash_model.local_attention

        def _local_sdpa(*args, **kwargs):
            kwargs["backend"] = "sdpa"
            return orig_local(*args, **kwargs)

        flash_model.local_attention = _local_sdpa
        for mod in ("triton.language", "triton"):
            sys.modules.pop(mod, None)

    want = a.device.lower()
    if want == "cuda" and not torch.cuda.is_available():
        log("no CUDA GPU: running on CPU (extremely slow)")
        want = "cpu"
    device = torch.device(want)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if a.precision == "fp32":
        dtype = torch.float32
    elif a.precision == "fp16" or not (device.type == "cuda" and torch.cuda.is_bf16_supported()):
        dtype = torch.float16 if device.type == "cuda" else torch.float32
    else:
        dtype = torch.bfloat16

    t0 = time.time()
    wan, flash = load_checkpoints(
        os.path.join(a.weights, "wan.safetensors"),
        os.path.join(a.weights, "flash.safetensors"),
        device=device,
        dtype=dtype,
    )
    sampler = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": a.seed,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    sampler.prepare_streaming(model=wan, prompt_embeds=wan.prompt_embeds, device=device, compute_dtype=dtype)

    W, H, U = a.w, a.h, a.u
    OW, OH = W * U, H * U
    log(f"RelayVSR ready in {time.time() - t0:.0f}s ({device.type}, {str(dtype).replace('torch.', '')}, "
        f"{W}x{H} -> {OW}x{OH}, window {a.window}, {'triton' if has_triton else 'pytorch attention'})")

    while True:
        first = io.read_msg()
        if first == QUIT:
            return
        if first == END:
            io.write_end()
            continue
        stream = CollaborativeFrameStream(
            wan_model=wan,
            flash_model=flash,
            wan_pipeline=sampler,
            prompt_embeds=wan.prompt_embeds,
            device=device,
            compute_dtype=dtype,
            window_size=a.window,
            seed=a.seed,
        )

        def packets(first_msg):
            i = 0
            msg = first_msg
            while True:
                rgb = torch.frombuffer(bytearray(msg), dtype=torch.uint8).view(H, W, 3).permute(2, 0, 1).contiguous()
                yield InputFrame(i, rgb, source_time=i / 25.0)
                i += 1
                msg = io.read_msg()
                if msg in (END, QUIT):
                    return

        n = 0
        t1 = time.time()
        with torch.no_grad():
            try:
                for result in stream.frames(packets(first)):
                    x = result.rgb[:, :, : H * 4, : W * 4].float()
                    if U != 4:
                        if U <= 2:
                            x = F.interpolate(x, size=(OH, OW), mode="area")
                        else:
                            x = F.interpolate(x, size=(OH, OW), mode="bicubic", align_corners=False, antialias=True)
                    x = x[0].add(1).mul_(127.5).round_().clamp_(0, 255).to(torch.uint8)
                    io.write_frame(x.permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                    n += 1
                    if n == 1 or n % 10 == 0:
                        log(f"frame {n} | {n / max(1e-3, time.time() - t1):.2f} fps")
            except ValueError as exc:
                if "empty stream" not in str(exc).lower():
                    raise
        io.write_end()
        log(f"stream done: {n} frames in {time.time() - t1:.1f}s")


# ---------------------------------------------------------------------------
# VOSR 2.0
# ---------------------------------------------------------------------------


def run_vosr(a, io: FramedIO) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from torchvision import transforms

    app = os.getcwd()
    sys.path.insert(0, app)
    if not a.triton:
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
    import inference_vosr_onestep as inf

    ckpt = a.ckpt
    with open(os.path.join(ckpt, "args.json"), "r", encoding="utf-8") as f:
        args = argparse.Namespace(**json.load(f))
    for k, v in dict(
        checkpoint=ckpt,
        upscale=a.u,
        process_size=512,
        align_method="wavelet",
        tile_size=a.tile,
        tile_overlap=32,
        vae_tile_size=None,
        vae_tile_overlap=None,
        posterior_mode=True,
        infer_steps=1,
        seed=a.seed,
        force_rerun=True,
        config="",
    ).items():
        setattr(args, k, v)
    if getattr(args, "auxiliary_time_cond", None) is None:
        args.auxiliary_time_cond = True
    args.auxiliary_time_cond = bool(args.auxiliary_time_cond)
    W, H, U = a.w, a.h, a.u
    OW, OH = W * U, H * U
    if OW * OH > 6_000_000:
        args.vae_tile_size, args.vae_tile_overlap = 1024, 128
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    from models.qwenimage_vae2d import AutoencoderKLQwenImage2D

    vae = AutoencoderKLQwenImage2D.from_pretrained(getattr(args, "ae_path", inf.QWEN_AE_PATH))
    vae.to(device).eval()
    venc = inf.load_dinov2(args, device)
    base_channel = 16
    model = inf.LightningDiT(
        input_size=args.resolution // 8,
        patch_size=args.patch_size,
        in_channels=2 * base_channel,
        out_channels=base_channel,
        hidden_size=args.dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        z_dims=args.enc_dim,
        encdim_ratio=args.encdim_ratio,
        auxiliary_time_cond=args.auxiliary_time_cond,
        use_qknorm=args.use_qknorm,
        use_swiglu=args.use_swiglu,
        use_rope=args.use_rope,
        use_rmsnorm=args.use_rmsnorm,
        wo_shift=args.wo_shift,
        num_fused_layers=len(args.layer_dinov2b_list),
    )
    weight = None
    for d in (os.path.join(ckpt, "clean_weights"), os.path.join(ckpt, "checkpoints"), ckpt):
        for name in ("ema_model.safetensors", "model.safetensors"):
            if os.path.isfile(os.path.join(d, name)):
                weight = os.path.join(d, name)
                break
        if weight:
            break
    if weight is None:
        raise FileNotFoundError(f"No .safetensors weights under {ckpt}")
    model.load_state_dict(load_file(weight), strict=False)
    model.to(device).eval()
    model.forward = model.forward_flexible
    vosr = inf.VOSR(
        time_dist=args.time_dist,
        cfg_ratio=args.cfg_ratio,
        cfg_scale=args.cfg_scale,
        interp_type=args.interp_type,
        accelerator=inf._inference_accelerator_stub(),
        t_start=args.t_start,
        t_end=args.t_end,
        args=args,
    )
    for m in (model, venc, vae):
        for p in m.parameters():
            p.requires_grad_(False)
    sample_fn = vosr.sample_onestep
    to_tensor = transforms.ToTensor()
    log(f"VOSR ready in {time.time() - t0:.0f}s ({device}, {W}x{H} -> {OW}x{OH}, tile {args.tile_size})")

    while True:
        msg = io.read_msg()
        if msg == QUIT:
            return
        if msg == END:
            io.write_end()
            continue
        raw = np.frombuffer(msg, dtype=np.uint8).reshape(H, W, 3)
        input_img = Image.fromarray(raw).resize((OW, OH), Image.BICUBIC)
        lq = to_tensor(input_img).unsqueeze(0).to(device) * 2.0 - 1.0
        t1 = time.time()
        with torch.no_grad():
            if args.tile_size > 0:
                sr_tensor = inf.tiled_latent_inference(model, vae, venc, lq, args, device=device, light_decoder=None)
            else:
                lq_latent, latents_mean, latents_std = inf.encode_dispatch(vae, lq, args, device)
                z_fea = inf.get_venc_features(venc, lq, args)
                sr_latent = sample_fn(model, lq_latent, n_steps=args.infer_steps, venc_fea=z_fea)
                sr_tensor = inf.decode_dispatch(vae, sr_latent, args, latents_mean, latents_std, None)
        sr_img = transforms.ToPILImage()(sr_tensor[0].cpu() * 0.5 + 0.5)
        if args.align_method == "wavelet":
            sr_img = inf.wavelet_color_fix(sr_img, input_img)
        elif args.align_method == "adain":
            sr_img = inf.adain_color_fix(sr_img, input_img)
        if sr_img.size != (OW, OH):
            sr_img = sr_img.resize((OW, OH), Image.BICUBIC)
        io.write_frame(sr_img.tobytes())
        log(f"frame {sr_img.size[0]}x{sr_img.size[1]} in {time.time() - t1:.2f}s")


# ---------------------------------------------------------------------------
# Kandinsky ImageSR 2.0 Flash (one-step image SR, applied per frame)
# ---------------------------------------------------------------------------

KANDINSKY_VSR_REPO = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
KANDINSKY_IMAGESR_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"


def run_kandinsky_imagesr(a, io: FramedIO) -> None:
    """Kandinsky ImageSR 2.0 Flash: prompt-free one-step SR, one image per frame.

    Scale 1 / 2 / 4 (the model bundle supports x1 enhancement, x2 and x4);
    ``--creativity 0..8`` trades fidelity for synthesized detail (default 4).
    """
    import warnings

    import numpy as np
    import torch
    from PIL import Image

    warnings.filterwarnings("ignore", message="NATTEN unavailable")
    if a.cache:
        os.environ["HF_HOME"] = a.cache
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from kandinsky_image_sr import KandinskyImageSRPipeline

    repo = a.repo or KANDINSKY_IMAGESR_REPO
    W, H = a.w, a.h
    scale = int(a.u or 4)
    if scale not in (1, 2, 4):
        raise SystemExit(f"Kandinsky ImageSR supports x1/x2/x4, got x{scale}")
    t0 = time.time()
    pipe = KandinskyImageSRPipeline.from_pretrained(repo, dtype=torch.bfloat16)
    pipe = pipe.to(a.device)
    try:
        pipe.enable_acceleration()
    except Exception as exc:  # optional fast path
        log(f"enable_acceleration skipped: {exc}")
    log(f"Kandinsky ImageSR ready in {time.time() - t0:.0f}s ({W}x{H} -> x{scale}, creativity {a.creativity}, {a.device})")

    n = 0
    t1 = time.time()
    while True:
        msg = io.read_msg()
        if msg == QUIT:
            return
        if msg == END:
            io.write_end()
            continue
        img = Image.fromarray(np.frombuffer(msg, dtype=np.uint8).reshape(H, W, 3))
        with torch.inference_mode():
            out = pipe(img, upscale_factor=scale, creativity=a.creativity).images[0]
        if out.size != (W * scale, H * scale):
            out = out.resize((W * scale, H * scale), Image.LANCZOS)
        io.write_frame(out.convert("RGB").tobytes())
        n += 1
        if n == 1 or n % 10 == 0:
            log(f"frame {n} | {n / max(1e-3, time.time() - t1):.2f} fps")
    # unreachable


def stream_kandinsky_clips(io: FramedIO, upscale, H: int, W: int, L: int, O: int) -> None:
    """Clip-streaming loop for the Kandinsky VSR engine (unit-tested without the model).

    Reads RGB24 frames from ``io`` and groups them into clips of ``L`` frames (the last
    clip may be shorter); ``upscale(list_of_frames)`` returns ``np.ndarray [n, OH, OW, 3]``.
    Up to ``O`` output frames at the end of a clip are held back and cross-faded with
    the next clip's first ``O`` frames.  END ends the current stream and the loop waits
    for the next one (one process serves every scene segment of a job); QUIT returns.
    """
    import numpy as np

    pending = None  # last O output frames of the previous clip (float32, cross-fade)
    buf: list = []

    def _flush_pending() -> None:
        nonlocal pending
        if pending is not None:
            for i in range(pending.shape[0]):
                io.write_frame(np.clip(np.round(pending[i]), 0, 255).astype(np.uint8).tobytes())
            pending = None

    # One process serves every stream (scene segment) of the job: END ends the current
    # stream and the loop goes back to waiting for the next one; QUIT exits.
    while True:
        eof = False
        quit_now = False
        while len(buf) < L and not eof:
            msg = io.read_msg()
            if msg == QUIT:
                quit_now = True
                break
            if msg == END:
                eof = True
                break
            buf.append(np.frombuffer(msg, dtype=np.uint8).reshape(H, W, 3))
        if quit_now:
            _flush_pending()
            return
        if not buf or (eof and pending is not None and len(buf) <= O):
            # end of stream (or only the overlap of the previous clip is left)
            _flush_pending()
            buf = []
            if eof:
                io.write_end()
            continue
        t1 = time.time()
        out = upscale(buf)
        n = out.shape[0]
        start = 0
        if pending is not None:
            k = min(O, n, pending.shape[0])
            if k > 0:
                w = np.linspace(1.0 / (k + 1), k / (k + 1), k, dtype=np.float32)[:, None, None, None]
                mix = np.round(pending[:k] * (1.0 - w) + out[:k].astype(np.float32) * w)
                mix = np.clip(mix, 0, 255).astype(np.uint8)
                for i in range(k):
                    io.write_frame(mix[i].tobytes())
            start = k
        keep = O if not eof else 0
        end = max(start, n - keep)
        for i in range(start, end):
            io.write_frame(np.ascontiguousarray(out[i]).tobytes())
        pending = out[end:].astype(np.float32) if (keep > 0 and end < n) else None
        buf = buf[len(buf) - O:] if (not eof and O > 0) else []
        log(f"clip of {n} frames: {end} written in {time.time() - t1:.1f}s")
        if eof:
            _flush_pending()
            io.write_end()
            buf = []


# ---------------------------------------------------------------------------
# Kandinsky-6-SR
# ---------------------------------------------------------------------------


def _patch_symlink_for_windows() -> None:
    """Windows without Developer Mode / admin cannot create symlinks (WinError 1314).

    kandinsky_sr links ``vae/kvae.safetensors`` to the VAE weights inside the
    Hugging Face snapshot; fall back to a hard link (same volume, no extra disk
    space) and then to a copy.
    """
    import pathlib

    orig = pathlib.Path.symlink_to

    def _safe_symlink_to(self, target, target_is_directory=False):
        try:
            return orig(self, target, target_is_directory)
        except OSError:
            src = str(target)
            if not os.path.isabs(src):
                src = os.path.join(os.path.dirname(os.path.abspath(str(self))), src)
            src = os.path.realpath(src)
            if os.path.isdir(src) or target_is_directory:
                import shutil

                shutil.copytree(src, str(self))
                return None
            try:
                os.link(src, str(self))
            except OSError:
                import shutil

                shutil.copyfile(src, str(self))
            return None

    pathlib.Path.symlink_to = _safe_symlink_to


def run_kandinsky(a, io: FramedIO) -> None:
    import numpy as np
    import torch

    _patch_symlink_for_windows()
    if a.cache:
        os.environ["HF_HOME"] = a.cache
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        import torch._dynamo

        torch._dynamo.config.suppress_errors = True
    except Exception:
        pass
    from kandinsky_sr.pipeline.components import scale_factor_for
    from kandinsky_sr.pipeline.config import SRConfig
    from kandinsky_sr.pipeline.factory import load_sr_pipeline
    from kandinsky_sr.pipeline.warmup import clip_base_resolution, compile_vae_decode, warmup

    W, H = a.w, a.h
    OW, OH = int(round(W * a.scale)), int(round(H * a.scale))
    if a.eager:
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        try:
            torch._dynamo.config.disable = True
        except Exception:
            pass
    kw = dict(
        enabled=True,
        checkpoint_path=a.repo or KANDINSKY_VSR_REPO,
        resolution_scale=a.scale,
        device=a.device,
        seed=a.seed,
        nabla="flex",
        vae_backend=a.vae_backend,
        tiles_batch_size=1,
    )
    if a.lowvram or a.vae_backend == "torch":
        kw.update(vae_backend="torch", decode_spatial_splits=2, decode_segment_frames=8)
    cfg = SRConfig(**kw)
    t0 = time.time()
    pipe = load_sr_pipeline(cfg, a.device, force=True, resolution_scale=a.scale)
    warmup(pipe.dit, scale_factor_for(pipe), a.device)
    try:
        compile_vae_decode(pipe, a.device, bases=[clip_base_resolution(pipe, (H, W))])
    except Exception as exc:  # pragma: no cover - optional compile step
        log(f"VAE pre-compile skipped: {exc}")
    log(f"Kandinsky ready in {time.time() - t0:.0f}s ({W}x{H} -> {OW}x{OH}, x{a.scale}, clips of {a.chunk} frames)")

    L = max(9, 1 + 8 * ((a.chunk - 1) // 8))
    O = max(0, min(a.overlap, (L - 1) // 2))

    def upscale(frames: list[np.ndarray]) -> np.ndarray:
        n = len(frames)
        t = 1 + 8 * ((n - 1 + 7) // 8)  # pad to 1 + 8k by repeating the last frame
        clip = frames + [frames[-1]] * (t - n)
        x = torch.from_numpy(np.stack(clip)).permute(0, 3, 1, 2).contiguous()  # T,C,H,W uint8
        with torch.inference_mode():
            out = pipe(video=x, seed=a.seed).frames[0]
        if out.ndim == 4:
            if out.shape[1] in (1, 3):
                out = out.permute(0, 2, 3, 1)  # T,C,H,W -> T,H,W,C
            elif out.shape[0] in (1, 3):
                out = out.permute(1, 2, 3, 0)  # C,T,H,W -> T,H,W,C
        out = out[:n]
        if out.shape[1] != OH or out.shape[2] != OW:
            out = torch.nn.functional.interpolate(
                out.permute(0, 3, 1, 2).float(), size=(OH, OW), mode="bicubic", align_corners=False
            )
            out = out.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        if out.dtype != torch.uint8:
            out = out.round().clamp(0, 255).to(torch.uint8)
        return out.detach().cpu().numpy()

    stream_kandinsky_clips(io, upscale, H, W, L, O)


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# SDXL "HiRes Fix" (tiled img2img detail pass)
# ---------------------------------------------------------------------------
SDXL_DEFAULT_PROMPT = "high detail, crisp texture, sharp focus, natural lighting, photographic"
SDXL_DEFAULT_NEGATIVE = "blurry, low quality, jpeg artifacts, oversharpened, painting, illustration"


def _sdxl_tile_positions(total: int, tile: int, overlap: int) -> list[int]:
    """Start offsets for tiles of ``tile`` px covering ``total`` px with ``overlap`` px overlap."""
    if total <= tile:
        return [0]
    step = max(1, tile - max(0, overlap))
    pos = list(range(0, total - tile + 1, step))
    if pos[-1] != total - tile:
        pos.append(total - tile)
    return pos


def _sdxl_feather(h: int, w: int, overlap: int) -> np.ndarray:
    """Separable tile blend weights: 1 inside, a short ramp to 0 at every tile edge."""
    import numpy as np

    o = max(1, min(int(overlap), h // 2, w // 2))
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, o, dtype=np.float32)
    wy[:o] = ramp
    wy[-o:] = ramp[::-1]
    wx[:o] = ramp
    wx[-o:] = ramp[::-1]
    return wy[:, None] * wx[None, :]


def run_sdxl(a, io: FramedIO) -> None:
    """SDXL HiRes Fix: Lanczos xN then tiled img2img at low denoise, per frame.

    Each input frame is upscaled to xN (PIL LANCZOS) and covered by tiles of
    ``--sdxl-tile`` px (``--sdxl-overlap`` overlap) that go through SDXL img2img
    with ``--denoise`` strength (Ultimate SD Upscale style); the tiles are
    feather-blended back together. The prompt is encoded once for the process.
    """
    import warnings

    import numpy as np
    import torch
    from PIL import Image
    from diffusers import StableDiffusionXLImg2ImgPipeline

    warnings.filterwarnings("ignore")
    W, H = a.w, a.h
    U = max(1, int(a.u or 2))
    OW, OH = W * U, H * U
    weights = a.sdxl_dir or os.path.join(os.getcwd(), "sdxl-base")
    if not os.path.isdir(weights):
        raise SystemExit(f"SDXL weights not found: {weights}")
    t0 = time.time()
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        weights, variant="fp16", torch_dtype=torch.float16, use_safetensors=True, add_watermarker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.to(a.device)
    prompt = (a.prompt or "").strip() or SDXL_DEFAULT_PROMPT
    negative = (a.negative or "").strip() or SDXL_DEFAULT_NEGATIVE
    denoise = max(0.01, min(0.95, float(a.denoise)))
    steps = max(1, int(a.steps))
    cfg = float(a.cfg)
    tile = max(256, int(a.sdxl_tile))
    overlap = max(8, int(a.sdxl_overlap))
    seed = int(a.seed)
    with torch.inference_mode():
        pe, npe, pp, npp = pipe.encode_prompt(
            prompt, prompt_2=None, device=a.device, num_images_per_prompt=1,
            do_classifier_free_guidance=cfg > 1.0, negative_prompt=negative,
        )
    log(
        f"sdxl ready in {time.time() - t0:.0f}s ({W}x{H} -> {OW}x{OH}, tile {tile} overlap {overlap}, "
        f"denoise {denoise}, steps {steps}, cfg {cfg}, {a.device})"
    )

    def run_tile(tile_rgb: np.ndarray, idx: int) -> np.ndarray:
        th, tw = tile_rgb.shape[:2]
        ph, pw = (8 - th % 8) % 8, (8 - tw % 8) % 8
        arr = tile_rgb
        if ph or pw:  # SDXL needs multiples of 8: pad by edge replication
            arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
        img = Image.fromarray(np.ascontiguousarray(arr))
        gen = torch.Generator(device=a.device).manual_seed(seed + idx)
        with torch.inference_mode():
            res = pipe(
                image=img, strength=denoise, num_inference_steps=steps, guidance_scale=cfg,
                prompt_embeds=pe, negative_prompt_embeds=npe,
                pooled_prompt_embeds=pp, negative_pooled_prompt_embeds=npp,
                generator=gen,
            ).images[0]
        out = np.asarray(res, dtype=np.uint8)
        return out[:th, :tw]

    def process(frame: np.ndarray) -> np.ndarray:
        big = frame
        if (OW, OH) != (W, H):
            big = np.asarray(Image.fromarray(frame).resize((OW, OH), Image.LANCZOS), dtype=np.uint8)
        xs = _sdxl_tile_positions(OW, tile, overlap)
        ys = _sdxl_tile_positions(OH, tile, overlap)
        if len(xs) == 1 and len(ys) == 1:
            return run_tile(big, 0)
        acc = np.zeros((OH, OW, 3), dtype=np.float32)
        wsum = np.zeros((OH, OW, 1), dtype=np.float32)
        idx = 0
        for y in ys:
            for x in xs:
                t = big[y:y + tile, x:x + tile]
                r = run_tile(t, idx)
                m = _sdxl_feather(r.shape[0], r.shape[1], overlap)
                acc[y:y + r.shape[0], x:x + r.shape[1]] += r.astype(np.float32) * m[..., None]
                wsum[y:y + r.shape[0], x:x + r.shape[1]] += m[..., None]
                idx += 1
        return np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)

    n = 0
    t1 = time.time()
    while True:
        msg = io.read_msg()
        if msg == QUIT:
            return
        if msg == END:
            io.write_end()
            continue
        frame = np.frombuffer(msg, dtype=np.uint8).reshape(H, W, 3)
        out = process(frame)
        io.write_frame(np.ascontiguousarray(out).tobytes())
        n += 1
        if n == 1 or n % 5 == 0:
            log(f"frame {n} | {n / max(1e-3, time.time() - t1):.2f} fps")


def main() -> int:
    ap = argparse.ArgumentParser(description="Frame-streaming adapter for the heavy video-SR engines")
    ap.add_argument("--engine", required=True,
                    choices=["relayvsr", "vosr", "kandinsky", "kandinsky_imagesr", "sdxl"])
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--u", type=int, default=0, help="output scale factor (engine default when 0)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    # relayvsr
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--precision", default="bf16")
    # vosr
    ap.add_argument("--ckpt", default=os.path.join("preset", "ckpts", "VOSR2"))
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--triton", action="store_true", help="allow torch.compile/Triton (needs triton-windows)")
    # kandinsky
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--repo", default="", help="HF repo (engine default when empty)")
    ap.add_argument("--creativity", type=int, default=4, help="Kandinsky ImageSR creativity 0..8")
    ap.add_argument("--cache", default="")
    ap.add_argument("--chunk", type=int, default=121)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--lowvram", action="store_true")
    ap.add_argument("--vae-backend", dest="vae_backend", default="torch", choices=("split", "torch"),
                    help="KVAE backend; 'torch' is the default because the 'split' compile hits a torch 2.10 inductor assertion")
    ap.add_argument("--eager", action="store_true", help="disable torch.compile (torch._dynamo)")
    # sdxl (HiRes Fix: Lanczos xN + tiled img2img at low denoise)
    ap.add_argument("--sdxl-dir", dest="sdxl_dir", default="", help="SDXL base folder (default ./sdxl-base)")
    ap.add_argument("--denoise", type=float, default=0.30, help="img2img strength (denoise) 0..1")
    ap.add_argument("--steps", type=int, default=25, help="total img2img steps (effective = steps * denoise)")
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--negative", default="")
    ap.add_argument("--sdxl-tile", dest="sdxl_tile", type=int, default=1024, help="tile size in px (multiple of 8)")
    ap.add_argument("--sdxl-overlap", dest="sdxl_overlap", type=int, default=128, help="tile overlap in px")
    a = ap.parse_args()

    # frames go to stdout as raw bytes; engine prints are discarded
    real_out = sys.stdout.buffer
    sys.stdout = open(os.devnull, "w")
    io = FramedIO()
    io.out = real_out
    if a.engine == "relayvsr":
        if a.u == 0:
            a.u = 4
        a.u = max(1, min(4, a.u))
        run_relayvsr(a, io)
    elif a.engine == "vosr":
        if a.u == 0:
            a.u = 2
        a.u = max(1, min(2, a.u))
        run_vosr(a, io)
    elif a.engine == "kandinsky_imagesr":
        run_kandinsky_imagesr(a, io)
    elif a.engine == "sdxl":
        if a.u == 0:
            a.u = 2
        run_sdxl(a, io)
    else:
        if a.u:
            a.scale = float(a.u)
        run_kandinsky(a, io)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 - report to the app log
        import traceback

        traceback.print_exc()
        log(f"error: {exc}")
        sys.exit(1)
