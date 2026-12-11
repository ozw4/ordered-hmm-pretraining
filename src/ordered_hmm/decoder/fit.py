"""Training loop shared by the three downstream tasks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn
from torch.utils.data import RandomSampler

from ordered_hmm.models.decoder import VoxelDecoder3D
from ordered_hmm.runtime import autocast, grad_scaler


class Task(Protocol):
    """Interface between the training loop and a downstream problem.

    ``loss`` receives the logits of a whole tile, halo included.
    """

    class_count: int
    grid: object

    def tiles(self, split: str) -> list: ...  # noqa: D102
    def targets(self, split: str, start: tuple) -> tuple: ...  # noqa: D102
    def loss(self, logits: torch.Tensor, targets: tuple) -> torch.Tensor: ...  # noqa: D102
    def evaluate(self, decoder: nn.Module, tokens, split: str, precision: str): ...  # noqa: D102
    def improved(self, new: Mapping, best: Mapping | None) -> bool: ...  # noqa: D102


@dataclass(frozen=True)
class FitConfig:
    """Optimizer settings; one step uses one tile.

    ``steps_per_epoch`` draws tiles with replacement. ``None`` visits every tile once
    per epoch in random order.
    """

    epochs: int = 50
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    precision: str = "float16"
    steps_per_epoch: int | None = None


def tile_order(count: int, seed: int, steps: int | None) -> list[int]:
    """Return the tile sequence of one epoch."""
    generator = torch.Generator().manual_seed(seed)
    if steps is None:
        return torch.randperm(count, generator=generator).tolist()
    return list(
        RandomSampler(
            range(count), replacement=True, num_samples=steps, generator=generator
        )
    )


def fit_decoder(
    task: Task,
    decoder: VoxelDecoder3D,
    tokens: tuple,
    config: FitConfig,
    seed: int,
    log: Callable[[dict], None] = lambda _: None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train on labeled tiles and return the best weights and validation metrics.

    ``tokens`` holds the embedding grid and its validity mask. The encoder is frozen,
    so its output is precomputed.
    """
    device = next(decoder.parameters()).device
    optimizer = torch.optim.AdamW(
        decoder.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scaler = grad_scaler(device, config.precision)
    tiles = task.tiles("train")
    best, best_state = None, {}
    for epoch in range(config.epochs):
        decoder.train()
        loss_sum = 0.0
        order = tile_order(len(tiles), seed + epoch, config.steps_per_epoch)
        for index in order:
            embeddings, valid = task.grid.read_tokens(*tokens, tiles[index])
            targets = tuple(t.to(device) for t in task.targets("train", tiles[index]))
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, config.precision):
                logits = decoder(embeddings[None].to(device), valid[None].to(device))
                loss = task.loss(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(decoder.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()
        metrics = task.evaluate(decoder, tokens, "validation", config.precision)
        metrics = {**metrics, "epoch": epoch, "train_loss": loss_sum / len(order)}
        log(metrics)
        if task.improved(metrics, best):
            best = metrics
            best_state = {
                k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()
            }
    return best_state, best
