"""Full-volume token embeddings from overlapping windows."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ordered_hmm.data.preprocessing import (
    PreprocessingConfig,
    preprocess,
    read_raw_crop,
    token_grid_shape,
    token_valid_mask,
)
from ordered_hmm.data.volume import XYZ, SeismicVolume
from ordered_hmm.models.vit import AmplitudeMAE3D
from ordered_hmm.runtime import autocast


@dataclass(frozen=True)
class EmbeddingConfig:
    """Sliding-window geometry and token validity."""

    window: XYZ = (128, 128, 128)
    overlap: XYZ = (64, 64, 64)
    min_valid_fraction: float = 0.5
    precision: str = "float32"


def window_starts(volume_shape: XYZ, patch: XYZ, config: EmbeddingConfig) -> Iterator:
    """Yield window origins that cover the patch-padded volume."""
    axes = []
    grid = token_grid_shape(volume_shape, patch)
    for tokens, p, window, overlap in zip(
        grid, patch, config.window, config.overlap, strict=True
    ):
        last = max(tokens * p - window, 0)
        starts = list(range(0, last + 1, window - overlap))
        axes.append(starts if starts[-1] == last else [*starts, last])
    return itertools.product(*axes)


def extract_embeddings(
    model: AmplitudeMAE3D,
    volume: SeismicVolume,
    config: EmbeddingConfig,
    preprocessing: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Average window embeddings per token.

    Returns float16 embeddings ``[TX, TY, TZ, D]`` and the boolean token mask.
    """
    device = next(model.parameters()).device
    patch = model.patch_size
    grid = token_grid_shape(volume.shape, patch)
    total = np.zeros((*grid, model.encoder_dim), dtype=np.float32)
    count = np.zeros(grid, dtype=np.uint32)
    model.eval()
    for start in window_starts(volume.shape, patch, config):
        crop = read_raw_crop(volume, start, config.window, preprocessing)
        valid = token_valid_mask(crop.valid, patch, config.min_valid_fraction)
        if not valid.any():
            continue
        x = torch.from_numpy(preprocess(crop, volume.stats, preprocessing)[None, None])
        mask = torch.from_numpy(valid[None])
        with torch.inference_mode(), autocast(device, config.precision):
            tokens, window_grid, _ = model.encode_tokens(x.to(device), mask.to(device))
        tokens = tokens[0].float().cpu().numpy().reshape(*window_grid, -1)
        origin = [s // p for s, p in zip(start, patch, strict=True)]
        extent = [
            min(w, g - o) for o, w, g in zip(origin, window_grid, grid, strict=True)
        ]
        source = tuple(slice(n) for n in extent)
        target = tuple(slice(o, o + n) for o, n in zip(origin, extent, strict=True))
        np.add(
            total[target],
            tokens[source],
            out=total[target],
            where=valid[source][..., None],
        )
        count[target] += valid[source]
    valid_tokens = count > 0
    embeddings = np.zeros(total.shape, dtype=np.float16)
    np.divide(
        total,
        count[..., None],
        out=embeddings,
        where=valid_tokens[..., None],
        casting="unsafe",
    )
    return embeddings, valid_tokens


def save_embeddings(root: Path, embeddings: np.ndarray, valid: np.ndarray) -> None:
    """Write ``embeddings.npy`` and ``valid_tokens.npy``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "embeddings.npy", embeddings)
    np.save(root / "valid_tokens.npy", valid)


def load_embeddings(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Open embeddings as a memory map together with the token mask."""
    root = Path(root)
    return (
        np.load(root / "embeddings.npy", mmap_mode="r"),
        np.load(root / "valid_tokens.npy"),
    )
