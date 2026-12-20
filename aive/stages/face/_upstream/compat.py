"""Minimal stand-ins for the BasicSR helpers the vendored face archs import.

The upstream CodeFormer / GFPGAN files only need three things from BasicSR: an
``ARCH_REGISTRY`` decorator, a logger and ``default_init_weights``. Keeping
them here avoids a BasicSR dependency (and its heavy import chain) while
leaving the architecture code itself untouched.
"""
from __future__ import annotations

import logging

import torch.nn as nn
import torch.nn.init as init


class _Registry:
    """Subset of BasicSR's ``ARCH_REGISTRY``: ``register()`` is a no-op decorator."""

    def register(self, name=None):
        if callable(name) or isinstance(name, type):
            return name

        def _decorator(obj):
            return obj

        return _decorator


ARCH_REGISTRY = _Registry()


def get_root_logger(logger_name: str = "face_restoration", log_level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(log_level)
    return logger


def default_init_weights(module_list, scale: float = 1, bias_fill: float = 0, **kwargs):
    """BasicSR's ``default_init_weights`` (kaiming normal for Conv2d/Linear)."""
    if not isinstance(module_list, list):
        module_list = [module_list]
    for module in module_list:
        for m in module.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                init.kaiming_normal_(m.weight, **kwargs)
                m.weight.data *= scale
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
            elif isinstance(m, nn.modules.batchnorm._BatchNorm):
                init.constant_(m.weight, 1)
                if m.bias is not None:
                    m.bias.data.fill_(bias_fill)
