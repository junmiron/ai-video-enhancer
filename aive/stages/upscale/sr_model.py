"""Super-resolution model registry, loading and ONNX export (M3).

Model families:

* ``shufflecugan_x2`` — ShuffleCUGAN x2 (UpCunet2x_fast), the anime default.
  Tiny (1.4M params); input dims must be multiples of 4 and >= 40.
* ``realesrgan_x4plus`` — Real-ESRGAN x4plus (RRDBNet, 16.7M params), the
  live-action / general default; no size constraints.
* ``fallin_soft`` / ``fallin_strong`` — Fallin x2 (same UpCunet2x_fast arch as
  ShuffleCUGAN, different weights); same size constraints.
* ``span_v2`` — Modern Spanimation V2 (SPAN: Conv3XC + SPAB blocks, 48ch),
  trained with norm=False; no size constraints. Needs a one-time kernel fusion
  after load (:func:`finalize_sr`).
* ``cyte_v1`` / ``openproteus`` — umzi2 compact SRVGG (Conv+PReLU stack +
  PixelShuffle + nearest-neighbor residual); no size constraints.

Both are loaded through a non-strict state-dict load that is *fatal on missing
inference keys* (same pattern as :func:`aive.stages.interpolate.rife_model.apply_rife_state`):
training-only extras may be ignored, but the model must never run with random
weights. Checkpoint wrappers are unwrapped here: Real-ESRGAN training releases
ship ``{'params_ema': ...}``, some community checkpoints ship plain state dicts.

ONNX export uses the legacy TorchScript exporter (``dynamo=False``) — the same
path proven for RIFE in M2 on this machine.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


# Registry names for SR models (manifest `task: sr`).
SR_MODELS = (
    "shufflecugan_x2",
    "realesrgan_x4plus",
    "fallin_soft",
    "fallin_strong",
    "span_v2",
    "cyte_v1",
    "openproteus",
    "hat_x4",
    "swinir_x4",
    "vrt_x4",
    "rvrt_x4",
    "basicvsr_pp_x4",
    "realbasicvsr_x4",
    "nerve_x2",
    "nerve_x4",
    "dat_x4",
    "dat_s_x4",
    "dat_2_x4",
    "dat_light_x4",
)


@dataclass(frozen=True)
class SRModelSpec:
    """Static properties of an SR model family."""

    name: str
    scale: int  # native output scale factor (x2 / x4)
    pad_mod: int  # input dims must be multiples of this (1 = no constraint)
    min_dim: int  # minimum input dim in px (0 = none); reflect-pad limit for cugan
    bytes_per_pixel: float  # conservative fp16 peak-activation estimate, per INPUT pixel
    max_scale: int = 4  # maximum supported clean scale factor without degradation
    fp32: bool = False  # model overflows in fp16 (NaN) -> run fp32 weights and fp32 TRT engine


SPECS: dict[str, SRModelSpec] = {
    "shufflecugan_x2": SRModelSpec(
        name="shufflecugan_x2", scale=2, pad_mod=4, min_dim=40, bytes_per_pixel=600.0, max_scale=2
    ),
    "realesrgan_x4plus": SRModelSpec(
        name="realesrgan_x4plus", scale=4, pad_mod=1, min_dim=0, bytes_per_pixel=2500.0, max_scale=4
    ),
    # Fallin: identical arch to ShuffleCUGAN (UpCunet2x_fast) -> same constraints (max 2x).
    "fallin_soft": SRModelSpec(
        name="fallin_soft", scale=2, pad_mod=4, min_dim=40, bytes_per_pixel=600.0, max_scale=2
    ),
    "fallin_strong": SRModelSpec(
        name="fallin_strong", scale=2, pad_mod=4, min_dim=40, bytes_per_pixel=600.0, max_scale=2
    ),
    # SPAN: all 3x3 padded convs at full res (48ch) + one 192ch cat map (max 2x).
    "span_v2": SRModelSpec(
        name="span_v2", scale=2, pad_mod=1, min_dim=0, bytes_per_pixel=1000.0, max_scale=2
    ),
    # Compact SRVGG: full-res conv stack; 24ch (Cyte) / 64ch (OpenProteus) (max 2x).
    "cyte_v1": SRModelSpec(
        name="cyte_v1", scale=2, pad_mod=1, min_dim=0, bytes_per_pixel=500.0, max_scale=2
    ),
    "openproteus": SRModelSpec(
        name="openproteus", scale=2, pad_mod=1, min_dim=0, bytes_per_pixel=1000.0, max_scale=2
    ),
    # Modern Hybrid Attention Transformer (HAT) — CVPR 2023 SOTA
    "hat_x4": SRModelSpec(
        name="hat_x4", scale=4, pad_mod=16, min_dim=32, bytes_per_pixel=2000.0, max_scale=4
    ),
    # SwinIR — Image Restoration Using Swin Transformer
    "swinir_x4": SRModelSpec(
        name="swinir_x4", scale=4, pad_mod=8, min_dim=16, bytes_per_pixel=1800.0, max_scale=4
    ),
    # Video Restoration Transformer (VRT)
    "vrt_x4": SRModelSpec(
        name="vrt_x4", scale=4, pad_mod=16, min_dim=64, bytes_per_pixel=4000.0, max_scale=4
    ),
    # Recurrent Video Restoration Transformer (RVRT)
    "rvrt_x4": SRModelSpec(
        name="rvrt_x4", scale=4, pad_mod=16, min_dim=64, bytes_per_pixel=3500.0, max_scale=4
    ),
    # BasicVSR++
    "basicvsr_pp_x4": SRModelSpec(
        name="basicvsr_pp_x4", scale=4, pad_mod=64, min_dim=64, bytes_per_pixel=2000.0, max_scale=4
    ),
    # RealBasicVSR (recurrent, SPyNet flow; x4 only; windowed clip runner)
    "realbasicvsr_x4": SRModelSpec(
        name="realbasicvsr_x4", scale=4, pad_mod=1, min_dim=64, bytes_per_pixel=3500.0, max_scale=4
    ),
    # NERVE (Phips/NERVE, ~1.8M params): norm-free Conv-ReLU-Conv blocks, x2 / x4
    "nerve_x2": SRModelSpec(
        name="nerve_x2", scale=2, pad_mod=1, min_dim=0, bytes_per_pixel=900.0, max_scale=2
    ),
    "nerve_x4": SRModelSpec(
        name="nerve_x4", scale=4, pad_mod=1, min_dim=0, bytes_per_pixel=900.0, max_scale=4
    ),
    # Dual Aggregation Transformer (DAT, ICCV 2023): window attention needs dims
    # divisible by the split size (H % 8, W % 32 for DAT / DAT-2 / DAT-light; W % 16 for DAT-S)
    # DAT / DAT-2 overflow in fp16 (measured: NaN output on real weights); fp32 is exact.
    "dat_x4": SRModelSpec(
        name="dat_x4", scale=4, pad_mod=32, min_dim=32, bytes_per_pixel=2600.0, max_scale=4, fp32=True
    ),
    "dat_s_x4": SRModelSpec(
        name="dat_s_x4", scale=4, pad_mod=16, min_dim=32, bytes_per_pixel=2400.0, max_scale=4
    ),
    "dat_2_x4": SRModelSpec(
        name="dat_2_x4", scale=4, pad_mod=32, min_dim=32, bytes_per_pixel=2600.0, max_scale=4, fp32=True
    ),
    "dat_light_x4": SRModelSpec(
        name="dat_light_x4", scale=4, pad_mod=32, min_dim=32, bytes_per_pixel=1200.0, max_scale=4
    ),
}


def spec_for(name: str) -> SRModelSpec:
    if name not in SPECS:
        raise ValueError(f"Unknown SR model '{name}'. Known: {list(SPECS)}")
    return SPECS[name]


def build_sr(name: str, device: str = "cuda", dtype=None):
    """Construct a fresh SR model for `name` (weights NOT loaded)."""
    if name in ("shufflecugan_x2", "fallin_soft", "fallin_strong"):
        from ._cugan_arch import UpCunet2x_fast

        # Fallin soft/strong are the same CUGAN-family arch as ShuffleCUGAN,
        # trained with different weights (verified: identical key layout).
        model = UpCunet2x_fast(in_channels=3, out_channels=3)
    elif name == "realesrgan_x4plus":
        from ._rrdbnet_arch import RRDBNet

        model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
    elif name == "span_v2":
        from ._span_arch import SPAN

        model = SPAN(num_in_ch=3, num_out_ch=3, feature_channels=48, upscale=2)
    elif name in ("cyte_v1", "openproteus"):
        from ._compact_arch import SRVGGNetCompact

        # Pinned to the checkpoint layouts (body module counts verified):
        # Cyte V1 SuperUltraCompact = feat 24 / 8 conv pairs; OpenProteus
        # Compact i2 70K = feat 64 / 16 conv pairs.
        if name == "cyte_v1":
            model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=24, num_conv=8, upscale=2)
        else:
            model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=2)
    elif name == "hat_x4":
        from ._hat_arch import HAT

        model = HAT(
            upscale=4,
            in_chans=3,
            img_size=64,
            window_size=16,
            embed_dim=180,
            depths=[6, 6, 6, 6, 6, 6],
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="pixelshuffle",
        )
    elif name == "swinir_x4":
        from ._swinir_arch import SwinIR

        # Official SwinIR-Large realSR config (matches 003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth)
        model = SwinIR(
            upscale=4,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6, 6, 6, 6],
            embed_dim=240,
            num_heads=[8, 8, 8, 8, 8, 8, 8, 8, 8],
            mlp_ratio=2,
            upsampler="nearest+conv",
            resi_connection="3conv",
        )
    elif name == "vrt_x4":
        from ._vrt_arch import VRT

        model = VRT(
            upscale=4,
            img_size=[6, 64, 64],
            window_size=[6, 8, 8],
            depths=[8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4],
            indep_reconsts=[11, 12],
            embed_dims=[120, 120, 120, 120, 120, 120, 120, 180, 180, 180, 180, 180, 180],
            num_heads=[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6],
            pa_frames=2,
            deformable_groups=12,
        )
    elif name == "rvrt_x4":
        from ._rvrt_arch import RVRT

        model = RVRT(
            upscale=4,
            clip_size=2,
            img_size=[2, 64, 64],
            window_size=[2, 8, 8],
            num_blocks=[1, 2, 1],
            depths=[2, 2, 2],
            embed_dims=[144, 144, 144],
            num_heads=[6, 6, 6],
            deformable_groups=12,
            attention_heads=12,
        )
    elif name == "basicvsr_pp_x4":
        from ._basicvsr_pp_arch import BasicVSRPlusPlus

        model = BasicVSRPlusPlus(mid_channels=64, num_blocks=7, is_low_res_input=True)
    elif name == "realbasicvsr_x4":
        from ._realbasicvsr_arch import RealBasicVSRNet

        # Released checkpoint (c64b20, REDS 150k): 64 ch, 20 propagation blocks,
        # 20 cleaning blocks; dynamic_refine_thres=5 is the upstream test setting.
        model = RealBasicVSRNet(
            mid_channels=64, num_propagation_blocks=20, num_cleaning_blocks=20, dynamic_refine_thres=5
        )
    elif name in ("nerve_x2", "nerve_x4"):
        from ._nerve_arch import NERVE

        model = NERVE(dim=64, n_blocks=24, upscale=2 if name == "nerve_x2" else 4)
    elif name in ("dat_x4", "dat_s_x4", "dat_2_x4", "dat_light_x4"):
        from ._dat_arch import DAT

        # Official x4 configs (options/Train/train_*_x4.yml):
        #   DAT       split [8,32], depth [6]*6, embed 180, heads 6, expansion 4, 1conv, pixelshuffle
        #   DAT-2     split [8,32], depth [6]*6, embed 180, heads 6, expansion 2, 1conv, pixelshuffle
        #   DAT-S     split [8,16], depth [6]*6, embed 180, heads 6, expansion 2, 1conv, pixelshuffle
        #   DAT-light depth [18],   embed 60, heads [6], expansion 2, 3conv, pixelshuffledirect
        cfg = {
            "dat_x4": dict(split_size=[8, 32], depth=[6] * 6, embed_dim=180, num_heads=[6] * 6,
                           expansion_factor=4, resi_connection="1conv", upsampler="pixelshuffle"),
            "dat_2_x4": dict(split_size=[8, 32], depth=[6] * 6, embed_dim=180, num_heads=[6] * 6,
                             expansion_factor=2, resi_connection="1conv", upsampler="pixelshuffle"),
            "dat_s_x4": dict(split_size=[8, 16], depth=[6] * 6, embed_dim=180, num_heads=[6] * 6,
                             expansion_factor=2, resi_connection="1conv", upsampler="pixelshuffle"),
            "dat_light_x4": dict(split_size=[8, 32], depth=[18], embed_dim=60, num_heads=[6],
                                 expansion_factor=2, resi_connection="3conv", upsampler="pixelshuffledirect"),
        }[name]
        model = DAT(upscale=4, in_chans=3, img_size=64, img_range=1.0, **cfg)
    else:
        raise ValueError(f"Unknown SR model '{name}'. Known: {list(SPECS)}")
    if dtype is not None:
        model = model.to(dtype=dtype)
    return model.to(device)


def unwrap_sr_state(state: dict) -> dict:
    """Unwrap training-checkpoint containers to a plain state dict.

    Real-ESRGAN releases ship ``{'params_ema': OrderedDict}``; some community
    checkpoints wrap in ``{'params': ...}``, OpenMMLab uses ``{'state_dict': ...}``,
    or are already plain dicts.
    """
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint container type: {type(state)!r}")
    for key in ("params_ema", "params", "state_dict"):
        inner = state.get(key)
        if isinstance(inner, dict) and any(
            hasattr(v, "shape") for v in list(inner.values())[:1]
        ):
            state = dict(inner)
            break

    # GAN-trained releases (e.g. RealBasicVSR) store both generator.* and the EMA
    # copy generator_ema.*; upstream inference uses the EMA weights (is_use_ema=True).
    ema_subset = {k[len("generator_ema."):]: v for k, v in state.items() if k.startswith("generator_ema.")}
    if ema_subset:
        state = ema_subset

    # Strip module wrappers: "generator.", "module.", "model."
    cleaned = {}
    for k, v in state.items():
        if k == "step_counter":
            continue
        new_k = k
        for prefix in ("generator.", "module.", "model."):
            if new_k.startswith(prefix):
                new_k = new_k[len(prefix):]
        cleaned[new_k] = v
    return cleaned


def load_sr_state_dict(weights_path: str | Path) -> dict:
    """Load + unwrap SR weights from disk."""
    import torch

    if str(weights_path).lower().endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(str(weights_path))
    else:
        try:
            state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        # Some checkpoints store tensors under a top-level key only.
        return unwrap_sr_state(state)
    raise TypeError(f"Unexpected checkpoint type: {type(state)!r}")


def apply_sr_state(model, state: dict) -> None:
    """Load an unwrapped state dict into the arch.

    Non-strict on purpose (training-only extras are ignored), but any key the
    inference arch needs must be present and shape-compatible — otherwise the
    model would run with random weights.
    """
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        sample = ", ".join(result.missing_keys[:6])
        raise RuntimeError(
            f"SR weights do not match the arch: {len(result.missing_keys)} "
            f"missing key(s), e.g. {sample}"
        )


def finalize_sr(model) -> None:
    """Post-load finalization for archs that need it.

    SPAN ships unfused Conv3XC branches (sk + 1x1/3x3/1x1); the checkpoint's
    cached eval_conv may be stale, so re-fuse from conv/sk once after loading.
    Idempotent and a no-op for archs without a ``fuse`` method.
    """
    fuse = getattr(model, "fuse", None)
    if callable(fuse):
        fuse()


def load_sr(name: str, weights_path: str | Path, device: str = "cuda", dtype=None):
    """Load SR model `name` from a checkpoint file."""
    model = build_sr(name, device=device, dtype=dtype)
    state = load_sr_state_dict(weights_path)
    apply_sr_state(model, state)
    finalize_sr(model)
    del state
    log.info("Loaded %s weights from %s", name, weights_path)
    return model


class SRExportWrapper:
    """Exports an SR arch to ONNX with named inputs/outputs.

    Input: ``input`` [1,3,H,W] (padded dims). Output: ``output``
    [1,3,H*scale,W*scale]. Single-tensor I/O keeps the TRT runner simple.
    """

    @staticmethod
    def export(model, spec: SRModelSpec, onnx_path: str | Path, height: int, width: int, opset: int = 18) -> Path:
        import torch

        from ...inference.onnx_export import _ensure_self_contained

        model.eval()
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        x = torch.zeros(1, 3, height, width, device=dev, dtype=dtype)
        onnx_path = Path(onnx_path)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                torch.onnx.export(
                    model,
                    (x,),
                    str(onnx_path),
                    input_names=["input"],
                    output_names=["output"],
                    opset_version=opset,
                    dynamo=False,  # legacy TorchScript exporter: TAS-proven for RIFE
                )
        _ensure_self_contained(onnx_path)
        log.info("Exported %s ONNX -> %s (%dx%d)", spec.name, onnx_path, width, height)
        return onnx_path
