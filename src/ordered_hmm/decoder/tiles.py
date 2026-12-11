"""Non-overlapping core tiles with a token halo around each core."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch

from ordered_hmm.data.preprocessing import token_grid_shape
from ordered_hmm.data.volume import XYZ


@dataclass(frozen=True)
class TileGrid:
    """Tile geometry of one volume; ``core`` and ``halo`` count tokens."""

    volume_shape: XYZ
    patch: XYZ
    core: XYZ
    halo: XYZ

    @property
    def token_shape(self) -> XYZ:
        """Return the token grid that covers the volume."""
        return token_grid_shape(self.volume_shape, self.patch)

    @property
    def core_voxels(self) -> XYZ:
        """Return the voxel size of one core."""
        return tuple(c * p for c, p in zip(self.core, self.patch, strict=True))

    def starts(self) -> list[XYZ]:
        """Return the first token of every core in x, y, z order."""
        axes = (
            range(0, n, c) for n, c in zip(self.token_shape, self.core, strict=True)
        )
        return list(itertools.product(*axes))

    def core_slices(self, start: XYZ) -> tuple[slice, slice, slice]:
        """Return the voxels of one core, cut at the volume edge."""
        return tuple(
            slice(s * p, min((s + c) * p, n))
            for s, c, p, n in zip(
                start, self.core, self.patch, self.volume_shape, strict=True
            )
        )

    def read_tokens(
        self, embeddings: np.ndarray, valid: np.ndarray, start: XYZ
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a core with its halo as ``[D, X, Y, Z]`` and the token mask.

        Tokens outside the volume are zero and invalid.
        """
        size = tuple(c + 2 * h for c, h in zip(self.core, self.halo, strict=True))
        source, target = [], []
        for s, h, n, total in zip(
            start, self.halo, size, self.token_shape, strict=True
        ):
            low, high = max(s - h, 0), min(s - h + n, total)
            source.append(slice(low, high))
            target.append(slice(low - s + h, high - s + h))
        tokens = np.zeros((*size, embeddings.shape[-1]), dtype=np.float32)
        mask = np.zeros(size, dtype=np.bool_)
        tokens[tuple(target)] = embeddings[tuple(source)]
        mask[tuple(target)] = valid[tuple(source)]
        tokens = np.ascontiguousarray(np.moveaxis(tokens, -1, 0))
        return torch.from_numpy(tokens), torch.from_numpy(mask)

    def crop_core(self, logits: torch.Tensor) -> torch.Tensor:
        """Remove the halo from ``[B, C, X, Y, Z]`` logits."""
        x, y, z = (
            slice(h * p, (h + c) * p)
            for h, c, p in zip(self.halo, self.core, self.patch, strict=True)
        )
        return logits[:, :, x, y, z]


def pad_block(block: np.ndarray, shape: tuple[int, ...], fill: float) -> np.ndarray:
    """Append ``fill`` at the end of every axis until ``shape`` is reached."""
    if block.shape == tuple(shape):
        return np.array(block)
    out = np.full(shape, fill, dtype=block.dtype)
    out[tuple(slice(n) for n in block.shape)] = block
    return out


def expand_tokens(tokens: np.ndarray, patch: tuple[int, ...], shape: tuple[int, ...]):
    """Repeat a token mask to voxel resolution and cut it to ``shape``."""
    for axis, repeats in enumerate(patch):
        tokens = np.repeat(tokens, repeats, axis=axis)
    return tokens[tuple(slice(n) for n in shape)]
