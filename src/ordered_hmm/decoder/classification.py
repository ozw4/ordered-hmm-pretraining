"""Voxel classification from a few labeled sections (F3 facies, Parihaka channel)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, pad

from ordered_hmm.decoder.tiles import TileGrid, expand_tokens, pad_block
from ordered_hmm.runtime import autocast

TIE_TOLERANCE = 1.0e-12


@dataclass
class ClassificationTask:
    """Labels and split masks of one layout, with its loss and metrics.

    ``labels`` holds class indices and -1 where unknown. ``masks`` holds boolean
    voxel masks for ``train``, ``validation`` and ``test``. The checkpoint with the
    best value of ``selection`` wins; later metrics break ties, and a leading minus
    means that smaller is better.
    """

    grid: TileGrid
    labels: np.ndarray
    masks: Mapping[str, np.ndarray]
    class_count: int
    selection: tuple[str, ...]
    test_precision: str
    info: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Derive balanced class weights from the training voxels."""
        counts = np.bincount(
            self.labels[self.masks["train"]], minlength=self.class_count
        )
        if (counts == 0).any():
            raise ValueError(
                f"every class needs training voxels, got {counts.tolist()}"
            )
        counts = torch.as_tensor(counts, dtype=torch.float32)
        self.class_weights = counts.sum() / (self.class_count * counts)

    def tiles(self, split: str) -> list:
        """Return cores that contain supervised voxels of one split."""
        mask = self.masks[split]
        return [s for s in self.grid.starts() if mask[self.grid.core_slices(s)].any()]

    def targets(self, split: str, start: tuple[int, int, int]) -> tuple:
        """Return labels and supervision of one core, padded to the full core size."""
        block, shape = self.grid.core_slices(start), self.grid.core_voxels
        labels = pad_block(self.labels[block], shape, -1).astype(np.int64)
        mask = pad_block(self.masks[split][block], shape, False)
        return torch.from_numpy(labels)[None], torch.from_numpy(mask)[None]

    def loss(self, logits: torch.Tensor, targets: tuple) -> torch.Tensor:
        """Return class-weighted cross entropy over supervised voxels.

        The halo is masked rather than cropped. Cropping the logits gives the same
        loss but another memory layout of the gradient, which rounds differently and
        leads to another decoder after many steps.
        """
        halo = [
            h * p
            for h, p in zip(self.grid.halo, self.grid.patch, strict=True)
            for _ in range(2)
        ]
        labels, mask = (pad(t, halo[::-1]) for t in targets)
        return self._cross_entropy(logits, labels, mask)[0]

    def _cross_entropy(self, logits: torch.Tensor, labels: torch.Tensor, mask) -> tuple:
        labels = labels[mask]
        selected = logits.movedim(1, -1)[mask].float()
        weights = self.class_weights.to(logits.device)[labels]
        losses = cross_entropy(selected, labels, reduction="none")
        total = weights.sum(dtype=torch.float32)
        return (losses * weights).sum(dtype=torch.float32) / total, total

    @torch.no_grad()
    def evaluate(
        self, decoder: nn.Module, tokens, split: str, precision: str
    ) -> dict[str, object]:
        """Score every supervised voxel of one split exactly once."""
        device = next(decoder.parameters()).device
        decoder.eval()
        n = self.class_count
        confusion = np.zeros((n, n), dtype=np.int64)
        loss_sum = weight_sum = 0.0
        for start in self.tiles(split):
            labels, mask = (t.to(device) for t in self.targets(split, start))
            embeddings, valid = self.grid.read_tokens(*tokens, start)
            with autocast(device, precision):
                logits = self.grid.crop_core(
                    decoder(embeddings[None].to(device), valid[None].to(device))
                )
                loss, weight = self._cross_entropy(logits, labels, mask)
            loss_sum += float(loss) * float(weight)
            weight_sum += float(weight)
            pairs = labels[mask] * n + logits.argmax(dim=1)[mask]
            confusion += torch.bincount(pairs, minlength=n * n).view(n, n).cpu().numpy()
        return {**classification_metrics(confusion), "loss": loss_sum / weight_sum}

    @torch.no_grad()
    def predict(
        self, decoder: nn.Module, tokens, precision: str, starts: list | None = None
    ) -> np.ndarray:
        """Return classes ``[X, Y, Z]``; invalid and undecoded voxels are -1."""
        device = next(decoder.parameters()).device
        decoder.eval()
        predicted = np.full(self.grid.volume_shape, -1, dtype=np.int8)
        for start in self.grid.starts() if starts is None else starts:
            embeddings, valid = self.grid.read_tokens(*tokens, start)
            with autocast(device, precision):
                logits = decoder(embeddings[None].to(device), valid[None].to(device))
            known = expand_tokens(valid.numpy(), self.grid.patch, logits.shape[2:])
            classes = logits.argmax(dim=1, keepdim=True).cpu()
            classes = torch.where(torch.from_numpy(known), classes, -1)
            block = self.grid.core_slices(start)
            inside = tuple(slice(b.stop - b.start) for b in block)
            predicted[block] = self.grid.crop_core(classes)[0, 0][inside].numpy()
        return predicted

    def improved(self, new: Mapping, best: Mapping | None) -> bool:
        """Apply the checkpoint selection rule."""
        if best is None:
            return True
        for rule in self.selection:
            name = rule.lstrip("-")
            gain = (new[name] - best[name]) * (-1 if rule.startswith("-") else 1)
            if abs(gain) > TIE_TOLERANCE:
                return gain > 0
        return False


def classification_metrics(confusion: np.ndarray) -> dict[str, object]:
    """Return IoU and F1 from a confusion matrix with true classes in rows.

    ``iou`` and ``f1`` are macro averages for more than two classes. For binary
    problems they refer to the positive class.
    """
    hits = np.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - hits
    iou = hits / np.maximum(union, 1)
    f1 = 2 * hits / np.maximum(union + hits, 1)
    binary = len(confusion) == 2
    return {
        "iou": float(iou[1] if binary else iou.mean()),
        "f1": float(f1[1] if binary else f1.mean()),
        "per_class_iou": iou.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion": confusion.tolist(),
    }
