"""Parihaka: submarine channels against the other facies."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ordered_hmm.data.volume import compute_stats
from ordered_hmm.decoder.classification import ClassificationTask
from ordered_hmm.decoder.tiles import TileGrid, expand_tokens
from ordered_hmm.surveys.layouts import LINES_PER_SIZE, Layouts, Lines

#: Names inside the ZIP archive; the same files also exist with ``parihaka_`` in front.
SEISMIC_FILE, LABEL_FILE = "data_train.npz", "labels_train.npz"
CHANNEL_CLASS = 5
#: Part of the hashed key that orders the tokens of a layout.
ORDER_KEY = "stable_hash_partial_section_token_footprints_v1"


def prepare(raw: Path, output: Path) -> None:
    """Convert the training volume from ``[time, X, Y]`` to ``[X, Y, time]``."""
    with np.load(_find(raw, SEISMIC_FILE)) as archive:
        amplitude = archive["data"].transpose(1, 2, 0).astype(np.float32, order="C")
    with np.load(_find(raw, LABEL_FILE)) as archive:
        labels = archive["labels"].transpose(1, 2, 0).astype(np.int8, order="C")
    if amplitude.shape != labels.shape:
        raise ValueError(f"shape mismatch: {amplitude.shape} and {labels.shape}")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "amplitude.npy", amplitude)
    np.save(output / "labels.npy", labels)
    compute_stats(amplitude).save(output / "stats.json")


def _find(raw: Path, name: str) -> Path:
    for path in (raw / name, raw / f"parihaka_{name}"):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} not found in {raw}")


def build_task(
    labels: np.ndarray,
    valid_tokens: np.ndarray,
    grid: TileGrid,
    settings: Mapping,
    layout: int,
    size: str,
) -> ClassificationTask:
    """Build the labels of one layout and budget."""
    layouts = Layouts.from_settings(settings)
    tokens = select_tokens(
        labels,
        valid_tokens,
        layouts,
        layout,
        size,
        settings["train_voxels"],
        grid.patch,
    )
    known = (labels > 0) & expand_tokens(valid_tokens, grid.patch, labels.shape)
    channel = np.where(
        labels > 0, (labels == CHANNEL_CLASS).astype(np.int8), np.int8(-1)
    )
    held_out = layouts.validation.mask(labels.shape)
    reserved = layouts.reserved.mask(labels.shape)
    active = layouts.train(layout, size).mask(labels.shape) & ~held_out
    masks = {
        "train": known
        & active[..., None]
        & expand_tokens(tokens, grid.patch, labels.shape),
        "validation": known & held_out[..., None],
        "test": known & ~(held_out | reserved)[..., None],
    }
    return ClassificationTask(
        grid,
        channel,
        masks,
        class_count=2,
        selection=("iou",),
        test_precision="float32",
        info={"tokens": int(tokens.sum())},
    )


def select_tokens(
    labels: np.ndarray,
    valid_tokens: np.ndarray,
    layouts: Layouts,
    layout: int,
    size: str,
    train_voxels: Mapping[str, int],
    patch: tuple[int, int, int],
) -> np.ndarray:
    """Sample section tokens up to a voxel budget, nested across budgets.

    Tokens are visited in a fixed hashed order. Every section first receives one
    token, then tokens are added until the voxel count is closest to the budget.
    """
    held_out = layouts.validation.mask(labels.shape)
    chosen: list[int] = []
    for name in LINES_PER_SIZE:
        counts = _voxels_per_line(
            labels, valid_tokens, layouts.train(layout, name), held_out, patch
        )
        totals = counts.sum(axis=0)
        order = sorted(
            np.flatnonzero(totals).tolist(),
            key=lambda i: _order_key(layout, np.unravel_index(i, valid_tokens.shape)),
        )
        for line in counts:
            if not line[chosen].any():
                chosen.append(next(i for i in order if line[i]))
        count = int(totals[chosen].sum())
        taken = set(chosen)
        for i in order:
            if i in taken:
                continue
            after = count + int(totals[i])
            closer = abs(after - train_voxels[name]) < abs(count - train_voxels[name])
            if count < train_voxels[name] and closer:
                chosen.append(i)
                count = after
            if after >= train_voxels[name]:
                break
        if name == size:
            break
    selected = np.zeros(valid_tokens.size, dtype=np.bool_)
    selected[chosen] = True
    return selected.reshape(valid_tokens.shape)


def _order_key(layout: int, xyz: tuple[int, ...]) -> tuple:
    x, y, z = (int(i) for i in xyz)
    text = f"layout_{layout:03d}|{x},{y},{z}|{ORDER_KEY}"
    return hashlib.sha256(text.encode()).hexdigest(), (x, y, z)


def _voxels_per_line(
    labels: np.ndarray,
    valid_tokens: np.ndarray,
    lines: Lines,
    held_out: np.ndarray,
    patch: tuple[int, int, int],
) -> np.ndarray:
    """Count usable voxels per section and flattened token.

    Voxels on an intersection belong to the first section that contains them.
    """
    free = ~held_out
    result = []
    for axis, indices in enumerate((lines.inline, lines.crossline)):
        for index in indices:
            traces = free.take(index, axis=axis)
            usable = (labels.take(index, axis=axis) > 0) & traces[:, None]
            for a, step in enumerate((patch[1 - axis], patch[2])):
                starts = np.arange(0, usable.shape[a], step)
                usable = np.add.reduceat(usable, starts, axis=a, dtype=np.int64)
            counts = np.zeros(valid_tokens.shape, dtype=np.int64)
            block = [slice(None)] * 3
            block[axis] = index // patch[axis]
            counts[tuple(block)] = usable
            result.append((counts * valid_tokens).ravel())
            free[(index, slice(None)) if axis == 0 else (slice(None), index)] = False
    return np.stack(result)
