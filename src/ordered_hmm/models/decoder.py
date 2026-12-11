"""Shared voxel decoder trained on frozen token embeddings."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.functional import interpolate


class _VoxelwiseLayerNorm(nn.LayerNorm):
    """Normalize channels independently at each voxel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class _UpsampleBlock(nn.Module):
    """Nearest-neighbor upsampling followed by a 3 x 3 x 3 convolution."""

    def __init__(
        self, in_channels: int, out_channels: int, factor: tuple[int, int, int]
    ) -> None:
        super().__init__()
        self.upsample_factor = factor
        self.convolution = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.normalization = _VoxelwiseLayerNorm(out_channels)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = interpolate(x, scale_factor=self.upsample_factor, mode="nearest")
        return self.activation(self.normalization(self.convolution(x)))


class VoxelDecoder3D(nn.Module):
    """Decode a token embedding grid into dense voxel logits."""

    def __init__(
        self,
        *,
        embedding_dim: int = 384,
        class_count: int = 6,
        hidden_channels: Sequence[int] = (128, 64, 32),
        upsample_factors: Sequence[tuple[int, int, int]] = ((2, 2, 2),) * 3,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.class_count = class_count
        self.upsample_factors = tuple(tuple(f) for f in upsample_factors)
        self.token_normalization = nn.LayerNorm(embedding_dim)
        self.input_projection = nn.Conv3d(embedding_dim, hidden_channels[0], 1)
        inputs = (hidden_channels[0], *hidden_channels[:-1])
        self.upsample_blocks = nn.ModuleList(
            _UpsampleBlock(i, o, f)
            for i, o, f in zip(
                inputs, hidden_channels, self.upsample_factors, strict=True
            )
        )
        self.logits_head = nn.Conv3d(hidden_channels[-1], class_count, 1)

    def forward(
        self, embeddings: torch.Tensor, token_valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return logits for ``[B, D, TX, TY, TZ]`` embeddings.

        Invalid tokens are zeroed before and after every stage so they cannot leak
        into valid voxels.
        """
        x = embeddings
        invalid = None if token_valid is None else ~token_valid.unsqueeze(1)
        if invalid is not None:
            x = x.masked_fill(invalid, 0.0)
        x = self.token_normalization(x.movedim(1, -1)).movedim(-1, 1)
        if invalid is not None:
            x = x.masked_fill(invalid, 0.0)
        x = self.input_projection(x)
        if invalid is not None:
            x = x.masked_fill(invalid, 0.0)
        for block in self.upsample_blocks:
            x = block(x)
            if invalid is not None:
                invalid = interpolate(
                    invalid.to(dtype=x.dtype),
                    scale_factor=block.upsample_factor,
                    mode="nearest",
                ).to(dtype=torch.bool)
                x = x.masked_fill(invalid, 0.0)
        return self.logits_head(x)


def receptive_field_halo(
    upsample_factors: Sequence[tuple[int, int, int]],
) -> tuple[int, int, int]:
    """Return the token halo needed by the decoder's full receptive field."""
    halo = []
    for axis in range(3):
        lower, upper = 0, math.prod(f[axis] for f in upsample_factors) - 1
        for factor in reversed(upsample_factors):
            lower = (lower - 1) // factor[axis]
            upper = (upper + 1) // factor[axis]
        halo.append(max(-lower, upper))
    return tuple(halo)
