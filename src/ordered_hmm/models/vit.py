"""3D Vision Transformer encoder with the MAE reconstruction decoder.

All initializations in the paper (random, MAE, Barlow Twins) share this class, so
every checkpoint carries the same parameter names. The reconstruction decoder is
only trained during MAE pretraining and its continuation.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def patchify_3d(x: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    """Convert ``[B, C, X, Y, Z]`` to ``[B, N, C, PX * PY * PZ]``."""
    batch, channels, *size = x.shape
    if any(s % p for s, p in zip(size, patch_size, strict=True)):
        raise ValueError(f"volume {tuple(size)} is not divisible by patch {patch_size}")
    (px, py, pz) = patch_size
    tx, ty, tz = (s // p for s, p in zip(size, patch_size, strict=True))
    return (
        x.reshape(batch, channels, tx, px, ty, py, tz, pz)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .contiguous()
        .reshape(batch, tx * ty * tz, channels, px * py * pz)
    )


def sincos_position_embedding(
    grid: tuple[int, int, int],
    dim: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return fixed 3D sine-cosine embeddings with shape ``[TX * TY * TZ, D]``."""
    axis_dim = 2 * math.ceil(math.ceil(dim / 3) / 2)
    axes = torch.meshgrid(
        *(torch.arange(n, device=device, dtype=torch.float32) for n in grid),
        indexing="ij",
    )
    parts = [_sincos_1d(axis.reshape(-1), axis_dim) for axis in axes]
    return torch.cat(parts, dim=1)[:, :dim].to(dtype=dtype).contiguous()


def _sincos_1d(positions: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequencies = torch.arange(half, device=positions.device, dtype=positions.dtype)
    frequencies = 1.0 / (10_000 ** (frequencies / half))
    angles = positions.unsqueeze(1) * frequencies.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block over ``[B, N, D]`` tokens."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        # Identity layers keep the parameter names ``mlp.0`` and ``mlp.3``.
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden, dim),
            nn.Identity(),
        )

    def forward(
        self, tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return transformed tokens with unchanged shape."""
        x = self.norm1(tokens)
        attended, _ = self.attention(
            x, x, x, key_padding_mask=key_padding_mask, need_weights=False
        )
        tokens = tokens + attended
        return tokens + self.mlp(self.norm2(tokens))


class TransformerStack(nn.Module):
    """Sequence of identical transformer blocks."""

    def __init__(self, dim: int, heads: int, depth: int) -> None:
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList(TransformerBlock(dim, heads) for _ in range(depth))

    def forward(
        self, tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply every block in order."""
        for layer in self.layers:
            tokens = layer(tokens, key_padding_mask)
        return tokens


class AmplitudeMAE3D(nn.Module):
    """Single-channel 3D ViT encoder plus a light reconstruction decoder."""

    def __init__(
        self,
        *,
        patch_size: tuple[int, int, int] = (8, 8, 8),
        encoder_dim: int = 384,
        encoder_depth: int = 8,
        encoder_heads: int = 6,
        decoder_dim: int = 256,
        decoder_depth: int = 4,
        decoder_heads: int = 4,
    ) -> None:
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.patch_volume = math.prod(self.patch_size)
        # The order of construction fixes the random initialization for a seed.
        self.patch_projection = nn.Linear(self.patch_volume, encoder_dim)
        self.encoder = TransformerStack(encoder_dim, encoder_heads, encoder_depth)
        self.encoder_to_decoder = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.empty(decoder_dim))
        self.decoder = TransformerStack(decoder_dim, decoder_heads, decoder_depth)
        self.prediction_head = nn.Linear(decoder_dim, self.patch_volume)
        nn.init.normal_(self.mask_token, std=0.02)
        self._positions: dict[tuple, torch.Tensor] = {}

    def forward(self, x: torch.Tensor, spatial_mask: torch.Tensor) -> dict:
        """Reconstruct all patches from the tokens left visible by ``spatial_mask``.

        Every sample must mask the same number of tokens, which the fixed masking
        ratio guarantees.
        """
        target, tokens, grid = self._project(x)
        batch = tokens.shape[0]
        visible = ~spatial_mask.reshape(batch, -1)
        position = self._position(grid, self.encoder_dim, tokens)
        position = position.unsqueeze(0).expand(batch, -1, -1)
        packed = tokens[visible].reshape(batch, -1, self.encoder_dim)
        packed = packed + position[visible].reshape(batch, -1, self.encoder_dim)
        latent = self.encoder_to_decoder(self.encoder(packed, None))

        mask_token = self.mask_token.to(dtype=latent.dtype).view(1, 1, -1)
        full = mask_token.expand(batch, tokens.shape[1], self.decoder_dim).clone()
        full[visible] = latent.reshape(-1, self.decoder_dim)
        full = full + self._position(grid, self.decoder_dim, latent).unsqueeze(0)
        prediction = self.prediction_head(self.decoder(full))
        return {
            "pred_patches": prediction.reshape(batch, -1, 1, self.patch_volume),
            "target_patches": target.detach(),
        }

    def encode_tokens(
        self, x: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, tuple[int, int, int], torch.Tensor | None]:
        """Encode all tokens; ``valid_mask`` is voxelwise or tokenwise.

        Returns tokens ``[B, N, D]``, the token grid, and the token-valid mask. A
        token is valid only if all of its voxels are valid.
        """
        _, tokens, grid = self._project(x)
        tokens = tokens + self._position(grid, self.encoder_dim, tokens).unsqueeze(0)
        token_valid = None
        if valid_mask is not None:
            if tuple(valid_mask.shape[1:]) == grid:
                token_valid = valid_mask.reshape(x.shape[0], -1)
            else:
                patches = patchify_3d(
                    valid_mask.unsqueeze(1).to(dtype=x.dtype), self.patch_size
                )
                token_valid = patches.squeeze(2).all(dim=-1)
            if not bool(token_valid.any(dim=1).all()):
                raise ValueError("each sample needs at least one valid token")
        padding = None if token_valid is None else ~token_valid
        return self.encoder(tokens, padding), grid, token_valid

    def _project(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]]:
        patches = patchify_3d(x, self.patch_size)
        grid = tuple(s // p for s, p in zip(x.shape[2:], self.patch_size, strict=True))
        flat = patches.reshape(x.shape[0], -1, self.patch_volume)
        return patches, self.patch_projection(flat), grid

    def _position(
        self, grid: tuple[int, int, int], dim: int, reference: torch.Tensor
    ) -> torch.Tensor:
        key = (grid, dim, reference.device, reference.dtype)
        if key not in self._positions:
            self._positions[key] = sincos_position_embedding(
                grid, dim, device=reference.device, dtype=reference.dtype
            )
        return self._positions[key]


def unfreeze_top_encoder_blocks(model: AmplitudeMAE3D, count: int) -> None:
    """Freeze the whole model except its last ``count`` encoder blocks."""
    model.requires_grad_(requires_grad=False)
    if count > 0:
        for block in model.encoder.layers[-count:]:
            block.requires_grad_(requires_grad=True)
