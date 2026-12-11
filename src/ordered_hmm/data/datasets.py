"""Deterministic crop datasets for the three pretraining objectives.

Every sample draws from ``SeedSequence([seed, epoch, index])``, so a sample does
not depend on the number of loader workers or on other samples.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch

from ordered_hmm.data.preprocessing import (
    PreprocessingConfig,
    RawCrop,
    preprocess,
    read_raw_crop,
    token_grid_shape,
    token_valid_mask,
)
from ordered_hmm.data.volume import XYZ, SeismicVolume
from ordered_hmm.masking import random_token_mask


@dataclass(frozen=True)
class CropConfig:
    """Crop geometry and the rule for rejecting mostly invalid crops."""

    crop_size: XYZ = (128, 128, 128)
    patch_size: XYZ = (8, 8, 8)
    min_valid_fraction: float = 0.1
    max_attempts: int = 16
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)

    @property
    def token_grid(self) -> XYZ:
        """Return the number of tokens along each axis."""
        return tuple(
            n // p for n, p in zip(self.crop_size, self.patch_size, strict=True)
        )


def sample_rng(seed: int, epoch: int, index: int) -> np.random.Generator:
    """Return the generator of one sample in one zero-based epoch."""
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, index]))


class CropDataset:
    """Base class that draws valid crops from one survey."""

    def __init__(
        self, volume: SeismicVolume, config: CropConfig, *, seed: int, length: int
    ) -> None:
        fits = zip(volume.shape, config.crop_size, strict=True)
        if any(dim < size for dim, size in fits):
            raise ValueError(f"crop {config.crop_size} exceeds volume {volume.shape}")
        self.volume = volume
        self.config = config
        self.seed = seed
        self.length = length
        # Shared memory lets persistent loader workers see the current epoch.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def __len__(self) -> int:
        """Return the number of crops per epoch."""
        return self.length

    def set_epoch(self, epoch: int) -> None:
        """Select the zero-based epoch used for sampling."""
        self._epoch.fill_(epoch)

    def rng(self, index: int) -> np.random.Generator:
        """Return the generator for ``index`` in the current epoch."""
        return sample_rng(self.seed, int(self._epoch.item()), index)

    def draw(self, rng: np.random.Generator, *, aligned: bool = False) -> RawCrop:
        """Draw crops until one is accepted by :meth:`accepts`."""
        step = self.config.patch_size if aligned else (1, 1, 1)
        geometry = zip(self.volume.shape, self.config.crop_size, step, strict=True)
        limits = [((dim - size) // s + 1, s) for dim, size, s in geometry]
        for _ in range(self.config.max_attempts):
            start = tuple(s * int(rng.integers(0, limit)) for limit, s in limits)
            crop = read_raw_crop(
                self.volume, start, self.config.crop_size, self.config.preprocessing
            )
            enough = float(np.mean(crop.valid)) >= self.config.min_valid_fraction
            if enough and self.accepts(crop):
                return crop
        raise ValueError(f"no valid crop after {self.config.max_attempts} attempts")

    def accepts(self, crop: RawCrop) -> bool:
        """Return whether a sufficiently valid crop can be used."""
        return True

    def finish(self, crop: RawCrop) -> np.ndarray:
        """Return the preprocessed crop as ``[1, X, Y, Z]``."""
        return preprocess(crop, self.volume.stats, self.config.preprocessing)[None]


class MaskedCropDataset(CropDataset):
    """Crops with random token masks for MAE pretraining."""

    def __init__(self, *args: object, mask_ratio: float = 0.75, **kwargs: object):
        super().__init__(*args, **kwargs)
        self.mask_ratio = mask_ratio

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        """Return one masked crop."""
        rng = self.rng(index)
        crop = self.draw(rng)
        return {
            "x": self.finish(crop),
            "valid": crop.valid,
            "mask": random_token_mask(self.config.token_grid, self.mask_ratio, rng),
        }


class RotatedPairDataset(CropDataset):
    """Two horizontally rotated views with matching token blocks.

    The views use different right-angle rotations of the same crop. Gaussian noise
    is added to the second view only.
    """

    def __init__(
        self,
        *args: object,
        regions: int = 128,
        window: XYZ = (2, 2, 1),
        noise_std: float = 0.6,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        crop, patch = self.config.crop_size, self.config.patch_size
        if crop[0] != crop[1] or patch[0] != patch[1] or window[0] != window[1]:
            raise ValueError("rotated views need square horizontal geometry")
        self.regions = regions
        self.window = tuple(window)
        self.noise_std = noise_std

    def accepts(self, crop: RawCrop) -> bool:
        """Require at least as many valid tokens as sampled regions."""
        tokens = token_valid_mask(crop.valid, self.config.patch_size)
        return int(np.count_nonzero(tokens)) >= self.regions

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        """Return two views, their validity and paired token indices."""
        crop = self.draw(self.rng(index))
        x = self.finish(crop)
        # The views restart the sample's generator; crop draws are not reused.
        rng = self.rng(index)
        turn_a, turn_b = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        if turn_a == turn_b:
            turn_b = (turn_b + 1) % 4
        blocks = self._sample_blocks(crop.valid, rng)
        view_b = np.rot90(x, turn_b, axes=(1, 2)).copy()
        valid_b = np.rot90(crop.valid, turn_b, axes=(0, 1)).copy()
        noise = rng.standard_normal(view_b.shape, dtype=np.float32)
        noise *= np.float32(self.noise_std)
        noise *= valid_b[None]
        view_b += noise
        return {
            "view_a": np.rot90(x, turn_a, axes=(1, 2)).copy(),
            "view_b": view_b,
            "valid_a": np.rot90(crop.valid, turn_a, axes=(0, 1)).copy(),
            "valid_b": valid_b,
            "pairs_a": self._rotate_indices(blocks, turn_a),
            "pairs_b": self._rotate_indices(blocks, turn_b),
        }

    def _sample_blocks(self, valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        tokens = token_valid_mask(valid, self.config.patch_size)
        limits = [n - w + 1 for n, w in zip(tokens.shape, self.window, strict=True)]
        offsets = np.stack(
            np.meshgrid(*(np.arange(w) for w in self.window), indexing="ij")
        ).reshape(3, -1)
        inside = np.ones(limits, dtype=bool)
        for offset in offsets.T:
            window = zip(offset, limits, strict=True)
            inside &= tokens[tuple(slice(o, o + n) for o, n in window)]
        anchors = np.zeros_like(tokens)
        anchors[tuple(slice(n) for n in limits)] = inside
        candidates = np.flatnonzero(anchors)
        if candidates.size < self.regions:
            raise ValueError("crop has too few fully valid token blocks")
        chosen = rng.choice(candidates, size=self.regions, replace=False)
        corner = np.asarray(np.unravel_index(chosen, tokens.shape), dtype=np.int64)
        members = corner[:, :, None] + offsets[:, None, :]
        return np.ravel_multi_index(tuple(members), tokens.shape).astype(np.int64)

    def _rotate_indices(self, indices: np.ndarray, turns: int) -> np.ndarray:
        grid = self.config.token_grid
        order = np.arange(np.prod(grid), dtype=np.int64)
        rotated = np.rot90(order.reshape(grid), turns, axes=(0, 1)).ravel()
        position = np.empty_like(order)
        position[rotated] = order
        return position[indices]


class OrderedTargetDataset(CropDataset):
    """Patch-aligned, unmasked crops with fixed pseudo-labels for every head."""

    def __init__(
        self, *args: object, labels: Mapping[int, np.ndarray], **kwargs: object
    ) -> None:
        super().__init__(*args, **kwargs)
        shape = token_grid_shape(self.volume.shape, self.config.patch_size)
        reference = next(iter(labels.values())) >= 0
        for k, values in labels.items():
            if values.shape != shape:
                raise ValueError(f"K={k} labels {values.shape} do not match {shape}")
            if values.max() >= k or not np.array_equal(values >= 0, reference):
                raise ValueError(f"K={k} labels are inconsistent")
        self.labels = dict(labels)
        self.labeled = reference

    def _window(self, crop: RawCrop) -> tuple[slice, ...]:
        geometry = zip(
            crop.start, self.config.patch_size, self.config.token_grid, strict=True
        )
        return tuple(slice(s // p, s // p + n) for s, p, n in geometry)

    def accepts(self, crop: RawCrop) -> bool:
        """Require at least one supervised token."""
        tokens = token_valid_mask(crop.valid, self.config.patch_size)
        return bool(np.any(tokens & self.labeled[self._window(crop)]))

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        """Return one crop with labels; unsupervised tokens are -1."""
        crop = self.draw(self.rng(index), aligned=True)
        window = self._window(crop)
        tokens = token_valid_mask(crop.valid, self.config.patch_size)
        supervised = tokens & self.labeled[window]
        sample = {"x": self.finish(crop), "valid": crop.valid, "supervised": supervised}
        for k, values in self.labels.items():
            target = np.asarray(values[window], dtype=np.int64)
            sample[f"k{k}"] = np.where(supervised, target, -1)
        return sample
