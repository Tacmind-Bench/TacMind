"""Frozen DINOv3 helpers for the native visuo JEPA model."""

from __future__ import annotations

import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def encode_cls(module: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """Encode ``(N, 3, H, W)`` RGB ImageNet tensors to CLS ``(N, D)``."""
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"expected (N, 3, H, W), got {tuple(frames.shape)}")
    param = next(module.parameters(), None)
    if param is not None:
        frames = frames.to(device=param.device, dtype=param.dtype)
    return module(frames).last_hidden_state[:, 0]
