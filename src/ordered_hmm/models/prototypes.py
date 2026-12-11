"""Cosine-similarity prototype heads that predict ordered pseudo-labels."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.functional import normalize


class OrderedPrototypeHead(nn.Module):
    """Affine projection followed by scaled cosine similarity to K prototypes."""

    def __init__(
        self,
        feature_dim: int,
        num_prototypes: int,
        projection_dim: int = 128,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_prototypes = num_prototypes
        self.temperature = temperature
        self.projection = nn.Linear(feature_dim, projection_dim)
        self.prototypes = nn.Parameter(torch.empty(num_prototypes, projection_dim))
        nn.init.normal_(self.prototypes, mean=0.0, std=1.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return logits ``[..., K]``."""
        projected = self.projection(features)
        prototypes = self.prototypes.to(dtype=projected.dtype)
        projected = normalize(projected, p=2, dim=-1)
        prototypes = normalize(prototypes, p=2, dim=-1)
        return torch.matmul(projected, prototypes.transpose(0, 1)) / self.temperature


class MultiResolutionOrderedPrototypeHeads(nn.Module):
    """One independent head per state count, for example K = 6, 8 and 10."""

    def __init__(
        self,
        feature_dim: int,
        ks: Sequence[int],
        projection_dim: int = 128,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.ks = tuple(ks)
        if not self.ks or list(self.ks) != sorted(set(self.ks)) or self.ks[0] < 2:
            raise ValueError("ks must be strictly increasing integers of at least 2")
        self.heads = nn.ModuleDict(
            {
                f"k{k}": OrderedPrototypeHead(
                    feature_dim, k, projection_dim, temperature
                )
                for k in self.ks
            }
        )

    def forward(self, features: torch.Tensor) -> dict[int, torch.Tensor]:
        """Return logits keyed by state count."""
        return {k: self.heads[f"k{k}"](features) for k in self.ks}
