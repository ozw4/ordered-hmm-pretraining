"""F3: six facies classes from a class-balanced sample of labeled section tokens."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ordered_hmm.data.volume import compute_stats
from ordered_hmm.decoder.classification import ClassificationTask
from ordered_hmm.decoder.tiles import TileGrid, expand_tokens
from ordered_hmm.surveys.layouts import LINES_PER_SIZE, Layouts, Lines

CLASS_COUNT = 6
MIN_LABELED_FRACTION = 0.5
MIN_MAJORITY_FRACTION = 0.7


def prepare(raw: Path, output: Path) -> None:
    """Join the three parts of the benchmark to ``[inline, crossline, time]``.

    The volume of the paper had passed through SEG-Y with IBM floating point numbers,
    and its last time sample was blank. Both are repeated here. The blank sample lies
    in tokens without valid data, so it is neither used as a label nor scored.
    """
    amplitude, labels = (_join_parts(raw, kind) for kind in ("seismic", "labels"))
    amplitude = _round_to_ibm(amplitude)
    amplitude[..., -1] = 0
    labels[..., -1] = 0
    if amplitude.shape != labels.shape:
        raise ValueError(f"shape mismatch: {amplitude.shape} and {labels.shape}")
    if not np.isin(labels, np.arange(CLASS_COUNT)).all():
        raise ValueError("the label volume contains unknown classes")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "amplitude.npy", amplitude)
    np.save(output / "labels.npy", labels.astype(np.int8))
    compute_stats(amplitude).save(output / "stats.json")


def _join_parts(raw: Path, kind: str) -> np.ndarray:
    """Place test set 1 before the training inlines and test set 2 after both."""
    parts = []
    for part in ("test1", "train", "test2"):
        name = f"{part}_{kind}.npy"
        path = next(raw.rglob(name), None)
        if path is None:
            raise FileNotFoundError(f"{name} not found in {raw}")
        parts.append(np.load(path))
    return np.concatenate([np.concatenate(parts[:2], axis=0), parts[2]], axis=1)


def _round_to_ibm(values: np.ndarray) -> np.ndarray:
    """Truncate to the 24-bit base-16 mantissa of IBM floating point numbers."""
    values = values.astype(np.float32).astype(np.float64)
    exponent = np.ceil(np.frexp(values)[1] / 4)
    step = np.exp2(4 * exponent - 24)
    return (np.trunc(values / step) * step).astype(np.float32)


def build_task(
    labels: np.ndarray,
    valid_tokens: np.ndarray,
    grid: TileGrid,
    settings: Mapping,
    layout: int,
    size: str,
) -> ClassificationTask:
    """Build the labels of one layout and budget.

    The first and last time samples carry no supervision. Test voxels are scored only
    where neither training planes of any layout nor validation planes pass.
    """
    layouts = Layouts.from_settings(settings)
    labels = np.asarray(labels, dtype=np.int8)
    tokens = select_tokens(
        labels,
        valid_tokens,
        layouts,
        layout,
        size,
        settings["rows_per_class"],
        grid.patch,
    )
    known = (labels >= 0) & expand_tokens(valid_tokens, grid.patch, labels.shape)
    eligible = known.copy()
    eligible[:, :, [0, -1]] = False
    held_out = layouts.validation.mask(labels.shape)
    candidates = layouts.reserved.mask(labels.shape) & ~held_out
    active = layouts.train(layout, size).mask(labels.shape) & candidates
    validation = eligible & held_out[..., None]
    masks = {
        "train": eligible
        & active[..., None]
        & expand_tokens(tokens, grid.patch, labels.shape),
        "validation": validation,
        "test": known & ~validation & ~(eligible & candidates[..., None]),
    }
    return ClassificationTask(
        grid,
        labels,
        masks,
        CLASS_COUNT,
        selection=("f1", "iou", "-loss"),
        test_precision="float32",
        info={"tokens": int(tokens.sum())},
    )


def select_tokens(
    labels: np.ndarray,
    valid_tokens: np.ndarray,
    layouts: Layouts,
    layout: int,
    size: str,
    rows_per_class: Mapping[str, int],
    patch: tuple[int, int, int],
) -> np.ndarray:
    """Sample equally many section tokens per class, nested across budgets.

    A token counts once per section. Tokens that also occur on a validation section
    are never sampled. The layout number seeds the sampling.
    """
    excluded = np.zeros(valid_tokens.shape, dtype=np.bool_)
    for row in section_rows(labels, valid_tokens, layouts.validation, patch):
        excluded[row[2:5]] = True
    rng = np.random.default_rng(layout)
    chosen: set[tuple] = set()
    for name in LINES_PER_SIZE:
        rows = [
            row
            for row in section_rows(
                labels, valid_tokens, layouts.train(layout, name), patch
            )
            if not excluded[row[2:5]]
        ]
        for label in range(CLASS_COUNT):
            pool = [r for r in rows if r[5] == label]
            kept = sum(r in chosen for r in pool)
            available = [r for r in pool if r not in chosen]
            needed = rows_per_class[name] - kept
            if needed > len(available):
                raise ValueError(f"class {label} has too few tokens for {name} labels")
            picks = range(needed)
            if needed < len(available):
                picks = rng.choice(len(available), size=needed, replace=False)
            chosen.update(available[i] for i in picks)
        if name == size:
            break
    selected = np.zeros(valid_tokens.shape, dtype=np.bool_)
    for row in chosen:
        selected[row[2:5]] = True
    return selected


def section_rows(
    labels: np.ndarray, valid_tokens: np.ndarray, lines: Lines, patch: tuple
) -> list[tuple]:
    """Return sorted ``(direction, line, x, y, z, class)`` rows of clear majority."""
    rows = []
    for direction, axis, indices in (
        ("inline", 0, lines.inline),
        ("crossline", 1, lines.crossline),
    ):
        for index in indices:
            token = index // patch[axis]
            section = np.array(labels.take(index, axis=axis))
            section[:, [0, -1]] = -1
            majority = _majority_class(section, (patch[1 - axis], patch[2]))
            majority[~valid_tokens.take(token, axis=axis)] = -1
            for a, z in np.argwhere(majority >= 0).tolist():
                xyz = (token, a, z) if axis == 0 else (a, token, z)
                rows.append((direction, index, *xyz, int(majority[a, z])))
    return sorted(rows)


def _majority_class(section: np.ndarray, patch: tuple[int, int]) -> np.ndarray:
    """Return the dominant class per token, or -1 where labels are sparse or mixed."""

    def block_sum(values: np.ndarray) -> np.ndarray:
        for axis, step in enumerate(patch):
            starts = np.arange(0, values.shape[axis], step)
            values = np.add.reduceat(values, starts, axis=axis, dtype=np.int64)
        return values

    counts = np.stack([block_sum(section == c) for c in range(CLASS_COUNT)])
    labeled = counts.sum(axis=0)
    winner = counts.argmax(axis=0)
    clear = (labeled / block_sum(np.ones_like(section)) >= MIN_LABELED_FRACTION) & (
        counts.max(axis=0) / np.maximum(labeled, 1) >= MIN_MAJORITY_FRACTION
    )
    return np.where(clear, winner, -1)
