"""Random token masking for MAE pretraining."""

from __future__ import annotations

import numpy as np


def random_token_mask(
    grid: tuple[int, int, int], ratio: float, rng: np.random.Generator
) -> np.ndarray:
    """Return a boolean token mask in which ``True`` marks hidden tokens."""
    if not 0.0 < ratio < 1.0:
        raise ValueError("mask ratio must lie strictly between 0 and 1")
    total = int(np.prod(grid))
    count = min(max(1, round(ratio * total)), total - 1)
    mask = np.zeros(total, dtype=bool)
    mask[rng.choice(total, size=count, replace=False)] = True
    return mask.reshape(grid)
