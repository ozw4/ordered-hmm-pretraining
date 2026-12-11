"""Validity masks, robust scaling and trace-wise automatic gain control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ordered_hmm.data.volume import XYZ, NormalizationStats, SeismicVolume


@dataclass(frozen=True)
class PreprocessingConfig:
    """Amplitude preprocessing shared by every stage and method."""

    normalized_clip: float = 8.0
    agc_window: int = 65
    agc_eps: float = 1.0e-3
    agc_clip: float = 5.0
    zero_time_radius: int = 16
    zero_trace_radius: int = 1


@dataclass(frozen=True)
class RawCrop:
    """Unscaled amplitude and voxel validity."""

    start: XYZ
    amplitude: np.ndarray
    valid: np.ndarray


def read_raw_crop(
    volume: SeismicVolume, start: XYZ, size: XYZ, config: PreprocessingConfig
) -> RawCrop:
    """Read a crop and mark unrecorded or zero-amplitude regions as invalid.

    A margin is read around the crop so that the zero-region dilation does not
    depend on the crop boundary.
    """
    radius = (config.zero_trace_radius,) * 2 + (config.zero_time_radius,)
    outer_start = tuple(s - r for s, r in zip(start, radius, strict=True))
    outer_size = tuple(n + 2 * r for n, r in zip(size, radius, strict=True))
    raw, valid = volume.read(outer_start, outer_size)
    valid = valid & ~zero_region_mask(raw, valid, config)
    inner = tuple(slice(r, r + n) for r, n in zip(radius, size, strict=True))
    if not np.isfinite(raw[valid]).all():
        raise ValueError("valid voxels contain non-finite amplitudes")
    return RawCrop(start, raw[inner], valid[inner])


def preprocess(
    crop: RawCrop, stats: NormalizationStats, config: PreprocessingConfig
) -> np.ndarray:
    """Clip, center, scale and gain-control a crop; invalid voxels become zero."""
    x = np.array(crop.amplitude, dtype=np.float32, copy=True)
    x[~crop.valid] = np.float32(stats.median)
    np.clip(x, stats.clip_low, stats.clip_high, out=x)
    np.subtract(x, np.float32(stats.median), out=x)
    np.divide(x, np.float32(stats.iqr + stats.eps), out=x)
    limit = np.float32(config.normalized_clip)
    np.clip(x, -limit, limit, out=x)
    x = trace_rms_agc(x, crop.valid, config)
    x[~crop.valid] = 0.0
    return x


def trace_rms_agc(
    x: np.ndarray, valid: np.ndarray, config: PreprocessingConfig
) -> np.ndarray:
    """Divide each trace by its centered moving RMS over valid samples."""
    values = np.where(valid, x, np.float32(0.0))
    power = _moving_sum(values * values, config.agc_window)
    count = _moving_sum(valid.astype(np.float32), config.agc_window)
    rms = np.sqrt(
        power / np.maximum(count, np.float32(1.0)) + np.float32(config.agc_eps)
    )
    limit = np.float32(config.agc_clip)
    result = np.clip(values / rms, -limit, limit)
    result[~valid] = 0.0
    return result.astype(np.float32, copy=False)


def _moving_sum(values: np.ndarray, window: int) -> np.ndarray:
    radius = window // 2
    padded = np.pad(values, ((0, 0), (0, 0), (radius, radius)))
    total = np.cumsum(padded, axis=2, dtype=np.float32)
    total = np.concatenate(
        (np.zeros((*total.shape[:2], 1), dtype=np.float32), total), axis=2
    )
    return total[:, :, window:] - total[:, :, :-window]


def zero_region_mask(
    raw: np.ndarray, valid: np.ndarray, config: PreprocessingConfig
) -> np.ndarray:
    """Return voxels near all-zero time slices or all-zero traces."""
    amplitude = np.nan_to_num(
        np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    ignorable = (amplitude == 0.0) | ~valid
    slices = valid.any(axis=(0, 1)) & ignorable.all(axis=(0, 1))
    traces = valid.any(axis=2) & ignorable.all(axis=2)
    slices = _dilate(slices, config.zero_time_radius, 0)
    for axis in (0, 1):
        traces = _dilate(traces, config.zero_trace_radius, axis)
    return slices[None, None, :] | traces[:, :, None]


def _dilate(mask: np.ndarray, radius: int, axis: int) -> np.ndarray:
    radius = min(radius, max(0, mask.shape[axis] - 1))
    result = mask.copy()
    moved = np.moveaxis(mask, axis, 0)
    out = np.moveaxis(result, axis, 0)
    for shift in range(1, radius + 1):
        out[shift:] |= moved[:-shift]
        out[:-shift] |= moved[shift:]
    return result


def token_valid_mask(
    valid: np.ndarray, patch_size: XYZ, min_fraction: float = 1.0
) -> np.ndarray:
    """Mark tokens in which at least ``min_fraction`` of the voxels are valid."""
    tx, ty, tz = (n // p for n, p in zip(valid.shape, patch_size, strict=True))
    px, py, pz = patch_size
    patches = valid.reshape(tx, px, ty, py, tz, pz)
    return patches.mean(axis=(1, 3, 5)) >= min_fraction


def token_grid_shape(volume_shape: XYZ, patch_size: XYZ) -> XYZ:
    """Return the token grid of a volume, counting partly covered border tokens."""
    return tuple(-(-n // p) for n, p in zip(volume_shape, patch_size, strict=True))
