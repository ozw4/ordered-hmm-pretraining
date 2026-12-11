"""Local Barlow Twins wrapper around the shared encoder."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn

from ordered_hmm.models.vit import AmplitudeMAE3D


class BarlowTwins3D(nn.Module):
    """Encode two views and project corresponding token blocks."""

    def __init__(self, backbone: AmplitudeMAE3D, projector_dim: int = 384) -> None:
        super().__init__()
        self.backbone = backbone
        dim = projector_dim
        self.projector = nn.Sequential(
            nn.Linear(backbone.encoder_dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        for module in (
            backbone.encoder_to_decoder,
            backbone.mask_token,
            backbone.decoder,
            backbone.prediction_head,
        ):
            module.requires_grad_(requires_grad=False)

    def forward(
        self,
        view_a: torch.Tensor,
        view_b: torch.Tensor,
        valid_a: torch.Tensor,
        valid_b: torch.Tensor,
        pairs_a: torch.Tensor,
        pairs_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return projections for matching token blocks.

        ``pairs_*`` has shape ``[B, K, W]``: ``K`` regions per crop, each listing the
        ``W`` tokens that are averaged before projection.
        """
        tokens_a, _, _ = self.backbone.encode_tokens(view_a, valid_a)
        tokens_b, _, _ = self.backbone.encode_tokens(view_b, valid_b)
        pooled_a = _pool_token_blocks(tokens_a, pairs_a)
        pooled_b = _pool_token_blocks(tokens_b, pairs_b)
        return (
            self.projector(pooled_a.flatten(0, 1)),
            self.projector(pooled_b.flatten(0, 1)),
        )

    def pretraining_parameters(self) -> Iterator[nn.Parameter]:
        """Yield patch projection, encoder and projector parameters."""
        yield from self.backbone.patch_projection.parameters()
        yield from self.backbone.encoder.parameters()
        yield from self.projector.parameters()


def _pool_token_blocks(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch, regions, window = indices.shape
    dim = tokens.shape[2]
    gather = indices.reshape(batch, regions * window).unsqueeze(-1).expand(-1, -1, dim)
    gathered = torch.gather(tokens, dim=1, index=gather)
    return gathered.reshape(batch, regions, window, dim).mean(dim=2)


def barlow_twins_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    *,
    redundancy_weight: float = 0.005,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Return the Barlow Twins objective, evaluated in float32."""
    with torch.autocast(device_type=z_a.device.type, enabled=False):
        a = _standardize(z_a.float(), eps)
        b = _standardize(z_b.float(), eps)
        correlation = (a.transpose(0, 1) @ b) / z_a.shape[0]
        on_diag = (1.0 - correlation.diagonal()).square().sum()
        off = ~torch.eye(correlation.shape[0], dtype=torch.bool, device=a.device)
        off_diag = correlation[off].square().sum()
        loss = on_diag + redundancy_weight * off_diag
    return {"loss": loss, "on_diag": on_diag, "off_diag": off_diag}


def _standardize(z: torch.Tensor, eps: float) -> torch.Tensor:
    centered = z - z.mean(dim=0)
    return centered * torch.rsqrt(centered.square().mean(dim=0) + eps)
