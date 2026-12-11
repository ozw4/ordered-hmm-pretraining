"""Devices, seeds and numerical precision."""

from __future__ import annotations

import os
import random
from contextlib import AbstractContextManager

import numpy as np
import torch

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


def resolve_device(name: str | None = None) -> torch.device:
    """Return the requested device, or CUDA when it is available."""
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch global generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def autocast(device: torch.device, precision: str) -> AbstractContextManager:
    """Return the autocast context; CPU runs always use float32."""
    enabled = device.type == "cuda" and precision != "float32"
    return torch.autocast(
        device.type, dtype=DTYPES.get(precision, torch.bfloat16), enabled=enabled
    )


def grad_scaler(device: torch.device, precision: str) -> torch.amp.GradScaler:
    """Return a gradient scaler that is active only for float16 on CUDA."""
    enabled = device.type == "cuda" and precision == "float16"
    return torch.amp.GradScaler(device.type, enabled=enabled)


def use_deterministic_kernels() -> None:
    """Request reproducible CUDA kernels for downstream training."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
