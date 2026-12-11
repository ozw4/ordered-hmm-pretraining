"""Saving and loading checkpoints without pickled objects."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def save_checkpoint(path: Path, **payload: object) -> None:
    """Write a checkpoint through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(payload, partial)
    partial.replace(path)


def load_checkpoint(path: Path) -> dict:
    """Read a checkpoint on the CPU, accepting tensors and plain containers only."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_encoder(path: Path, model: nn.Module) -> nn.Module:
    """Load encoder weights from a pretraining checkpoint."""
    model.load_state_dict(load_checkpoint(path)["model"])
    return model
