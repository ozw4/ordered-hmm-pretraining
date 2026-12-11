"""Simultaneous interpretation of several horizons from a few sections (Volve)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ordered_hmm.decoder.tiles import TileGrid, pad_block
from ordered_hmm.runtime import autocast


@dataclass
class HorizonTask:
    """Fractional horizon samples and lateral split masks of one layout.

    ``samples`` is ``[H, X, Y]`` in samples of the full volume, ``masks`` are boolean
    arrays of the same shape, and ``grid`` covers the decoded time window, which
    begins at sample ``window_start``.
    """

    grid: TileGrid
    window_start: int
    samples: np.ndarray
    masks: Mapping[str, np.ndarray]
    names: tuple[str, ...]
    test_precision: str
    info: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Require training picks on every horizon."""
        if not self.masks["train"].any(axis=(1, 2)).all():
            raise ValueError("every horizon needs training picks")

    @property
    def class_count(self) -> int:
        """Return the number of decoder output channels."""
        return len(self.names)

    def tiles(self, split: str) -> list:
        """Return lateral cores that contain picks of one split."""
        mask = self.masks[split].any(axis=0)
        return [
            s for s in self.grid.starts() if mask[self.grid.core_slices(s)[:2]].any()
        ]

    def targets(self, split: str, start: tuple[int, int, int]) -> tuple:
        """Return samples and supervision of one core, padded to the core size."""
        block = (slice(None), *self.grid.core_slices(start)[:2])
        shape = (len(self.names), *self.grid.core_voxels[:2])
        samples = pad_block(self.samples[block], shape, np.nan)
        mask = pad_block(self.masks[split][block], shape, False)
        return torch.from_numpy(samples)[None], torch.from_numpy(mask)[None]

    def loss(self, logits: torch.Tensor, targets: tuple) -> torch.Tensor:
        """Average the cross entropy per horizon, then over horizons with picks.

        A fractional sample is shared linearly between its two neighboring bins.
        """
        logits = self.grid.crop_core(logits)
        samples, mask = targets
        samples = samples - self.window_start
        samples = torch.where(mask, samples, torch.zeros_like(samples))
        floor = torch.floor(samples).long()
        ceil = torch.clamp(floor + 1, max=logits.shape[-1] - 1)
        upper = samples - floor.to(samples.dtype)
        log_p = torch.log_softmax(logits.float(), dim=-1)
        losses = -(
            (1.0 - upper) * log_p.gather(-1, floor[..., None])[..., 0]
            + upper * log_p.gather(-1, ceil[..., None])[..., 0]
        )
        means = [
            losses[:, h][mask[:, h]].mean(dtype=torch.float32)
            for h in range(len(self.names))
            if mask[:, h].any()
        ]
        return torch.stack(means).mean()

    @torch.no_grad()
    def evaluate(
        self, decoder: nn.Module, tokens, split: str, precision: str
    ) -> dict[str, object]:
        """Compute errors per horizon over a split, then average the horizons."""
        predicted = self.predict(decoder, tokens, precision, self.tiles(split))
        mae, within2 = [], []
        for h, mask in enumerate(self.masks[split]):
            error = np.abs(predicted[h][mask] - self.samples[h][mask])
            error = error.astype(np.float64)
            mae.append(float(error.mean()))
            within2.append(float((error <= 2.0).mean()))
        return {
            "mae": float(np.mean(mae)),
            "within2": float(np.mean(within2)),
            "per_horizon_mae": dict(zip(self.names, mae, strict=True)),
            "per_horizon_within2": dict(zip(self.names, within2, strict=True)),
        }

    @torch.no_grad()
    def predict(
        self, decoder: nn.Module, tokens, precision: str, starts: list | None = None
    ) -> np.ndarray:
        """Return expected samples ``[H, X, Y]``; undecoded traces are NaN."""
        device = next(decoder.parameters()).device
        decoder.eval()
        predicted = np.full(self.samples.shape, np.nan, dtype=np.float32)
        for start in self.grid.starts() if starts is None else starts:
            embeddings, valid = self.grid.read_tokens(*tokens, start)
            with autocast(device, precision):
                logits = self.grid.crop_core(
                    decoder(embeddings[None].to(device), valid[None].to(device))
                )
            probability = torch.softmax(logits.float(), dim=-1)
            index = torch.arange(logits.shape[-1], device=device, dtype=torch.float32)
            samples = self.window_start + (probability * index).sum(dim=-1)
            samples = samples[0].cpu().numpy()
            x, y = self.grid.core_slices(start)[:2]
            predicted[:, x, y] = samples[:, : x.stop - x.start, : y.stop - y.start]
        return predicted

    def improved(self, new: Mapping, best: Mapping | None) -> bool:
        """Keep the checkpoint with the lowest validation error."""
        return best is None or new["mae"] < best["mae"]
