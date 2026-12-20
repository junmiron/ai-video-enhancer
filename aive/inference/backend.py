"""PyTorch CUDA runner (fallback backend + reference for TRT validation).

Contract: all runners take NCHW float32 numpy input and return NCHW float32
numpy output. Model adapters handle normalization/denormalization around this.

No Vulkan/ncnn runner: the only Python binding for nihui's rife-ncnn-vulkan
(``rife-ncnn-vulkan-python``, last release 1.2.1) is sdist-only (needs the Vulkan
SDK + SWIG + MSVC to build), exposes ``Rife(gpuid, model).process(PIL, PIL)`` at
the t=0.5 midpoint only (no timestep, no rife-v4.25 weights), and so cannot
honour this app's ``runner(img0, img1, t)`` contract.  Removing the UI option
was the honest fix (see docs/specs.md, Spec 6: Inference Backends).
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


class TorchRunner:
    def __init__(self, model, device: str = "cuda", dtype=None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.model = model.to(self.device).eval()
        if self.dtype == torch.float16:
            self.model = self.model.half()

    def infer(self, x_nchw_f32: np.ndarray) -> np.ndarray:
        import torch

        t = torch.from_numpy(np.ascontiguousarray(x_nchw_f32)).to(self.device, non_blocking=True).to(self.dtype)
        with torch.no_grad():
            out = self.model(t)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.float().cpu().numpy()


class ONNXRunner:
    """ONNX Runtime execution provider wrapper (CUDA / DirectML / CPU fallback)."""

    def __init__(self, onnx_path: str, provider: str | None = None):
        import onnxruntime as ort

        available = ort.get_available_providers()
        if provider:
            providers = [provider] if provider in available else available
        else:
            providers = [p for p in ["CUDAExecutionProvider", "DmlExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"] if p in available]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        log.info("ONNXRunner initialized (%s) using providers: %s", onnx_path, self.session.get_providers())

    def infer(self, x_nchw_f32: np.ndarray) -> np.ndarray:
        inp = {self.input_name: np.ascontiguousarray(x_nchw_f32, dtype=np.float32)}
        out = self.session.run([self.output_name], inp)[0]
        return out

