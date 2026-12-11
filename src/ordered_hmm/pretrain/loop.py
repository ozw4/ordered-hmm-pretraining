"""Data loading and the epoch loop shared by all pretraining objectives."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ordered_hmm.checkpoint import load_checkpoint, save_checkpoint
from ordered_hmm.data.datasets import CropDataset
from ordered_hmm.runtime import autocast, grad_scaler, seed_everything


def build_loader(
    dataset: CropDataset,
    batch_size: int,
    workers: int,
    seed: int,
    device: torch.device,
    *,
    drop_last: bool = False,
) -> DataLoader:
    """Return a shuffled loader whose order depends only on ``seed``."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        drop_last=drop_last,
        pin_memory=device.type == "cuda",
        prefetch_factor=2 if workers else None,
        persistent_workers=workers > 0,
        worker_init_fn=partial(_seed_worker, seed),
    )


def _seed_worker(seed: int, worker: int) -> None:
    seed_everything(seed + worker)


@dataclass
class Objective:
    """A trainable model together with its loss.

    ``loss`` maps a batch on the device to a dictionary with the entry ``loss``.
    ``modules`` are saved with the checkpoint; the encoder is called ``model``.
    """

    modules: Mapping[str, nn.Module]
    parameters: Sequence[nn.Parameter]
    optimizer: torch.optim.Optimizer
    loss: Callable[[Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]]
    set_mode: Callable[[], None]


def train(
    objective: Objective,
    loader: DataLoader,
    output: Path,
    *,
    epochs: int,
    precision: str,
    grad_clip: float,
    device: torch.device,
    max_steps: int | None = None,
) -> None:
    """Train and write ``output``; an interrupted run continues after its last epoch.

    ``max_steps`` stops early for a short test and writes the checkpoint as it is.
    """
    state_path = output.with_suffix(".state.pt")
    log_path = output.with_suffix(".jsonl")
    scaler = grad_scaler(device, precision)
    first, step = 1, 0
    if state_path.is_file():
        first, step = _restore(objective, loader, state_path)
    elif log_path.is_file():
        log_path.unlink()
    for epoch in range(first, epochs + 1):
        loader.dataset.set_epoch(epoch - 1)
        objective.set_mode()
        totals: dict[str, float] = defaultdict(float)
        started, batches = time.time(), 0
        for raw in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
            objective.optimizer.zero_grad(set_to_none=True)
            with autocast(device, precision):
                losses = objective.loss(batch)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"non-finite loss at step {step}")
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(objective.optimizer)
            norm = nn.utils.clip_grad_norm_(
                objective.parameters,
                grad_clip,
                error_if_nonfinite=not scaler.is_enabled(),
            )
            scaler.step(objective.optimizer)
            scaler.update()
            for name, value in (*losses.items(), ("grad_norm", norm)):
                totals[name] += float(value.detach())
            step += 1
            batches += 1
            if step == max_steps:
                break
        record = {name: value / batches for name, value in totals.items()}
        record = {
            "epoch": epoch,
            "step": step,
            "seconds": time.time() - started,
            **record,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as log:
            log.write(json.dumps(record) + "\n")
        if step == max_steps:
            break
        _save_state(objective, loader, state_path, epoch, step)
    modules = {name: module.state_dict() for name, module in objective.modules.items()}
    save_checkpoint(output, **modules, epoch=epoch, step=step)
    state_path.unlink(missing_ok=True)


def _save_state(
    objective: Objective, loader: DataLoader, path: Path, epoch: int, step: int
) -> None:
    save_checkpoint(
        path,
        modules={name: m.state_dict() for name, m in objective.modules.items()},
        optimizer=objective.optimizer.state_dict(),
        generator=loader.generator.get_state(),
        epoch=epoch,
        step=step,
    )


def _restore(objective: Objective, loader: DataLoader, path: Path) -> tuple[int, int]:
    state = load_checkpoint(path)
    for name, module in objective.modules.items():
        module.load_state_dict(state["modules"][name])
    objective.optimizer.load_state_dict(state["optimizer"])
    loader.generator.set_state(state["generator"])
    return state["epoch"] + 1, state["step"]
