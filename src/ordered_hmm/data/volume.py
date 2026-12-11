"""Amplitude volumes stored as ``[inline, crossline, time]`` NumPy arrays."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

XYZ = tuple[int, int, int]


@dataclass(frozen=True)
class NormalizationStats:
    """Survey-wide clipping limits, median and interquartile range."""

    clip_low: float
    clip_high: float
    median: float
    iqr: float
    eps: float = 1.0e-6

    def save(self, path: Path) -> None:
        """Write the statistics as JSON."""
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> NormalizationStats:
        """Read statistics, ignoring unrelated keys."""
        data = json.loads(Path(path).read_text())
        return cls(**{key: float(data[key]) for key in cls.__dataclass_fields__})


class SeismicVolume:
    """Memory-mapped amplitude with statistics and an optional live-trace mask."""

    def __init__(
        self,
        amplitude_path: Path | str,
        stats: NormalizationStats,
        valid_traces_path: Path | str | None = None,
    ) -> None:
        self.amplitude_path = Path(amplitude_path)
        self.valid_traces_path = Path(valid_traces_path) if valid_traces_path else None
        self.stats = stats
        self._pid: int | None = None
        self.shape: XYZ = tuple(int(n) for n in self._open()[0].shape)

    @classmethod
    def from_directory(cls, root: Path | str) -> SeismicVolume:
        """Open a survey directory written by ``ordered-hmm prepare``."""
        root = Path(root)
        mask = root / "valid_traces.npy"
        return cls(
            root / "amplitude.npy",
            NormalizationStats.load(root / "stats.json"),
            mask if mask.is_file() else None,
        )

    def __getstate__(self) -> dict:
        """Drop open memory maps so that workers reopen the files."""
        state = dict(self.__dict__)
        state["_pid"] = None
        state.pop("_arrays", None)
        return state

    def _open(self) -> tuple[np.ndarray, np.ndarray | None]:
        if self._pid != os.getpid():
            amplitude = np.load(self.amplitude_path, mmap_mode="r")
            if amplitude.ndim != 3:
                raise ValueError("amplitude must be a 3D array")
            mask = None
            if self.valid_traces_path is not None:
                mask = np.load(self.valid_traces_path, mmap_mode="r")
                if mask.shape != amplitude.shape[:2] or mask.dtype != np.bool_:
                    raise ValueError("live-trace mask must be boolean [X, Y]")
            self._arrays = (amplitude, mask)
            self._pid = os.getpid()
        return self._arrays

    def read(self, start: XYZ, size: XYZ) -> tuple[np.ndarray, np.ndarray]:
        """Return a crop and its source-valid mask, padding outside the volume."""
        amplitude, traces = self._open()
        crop = np.zeros(size, dtype=amplitude.dtype)
        valid = np.zeros(size, dtype=bool)
        low = [max(s, 0) for s in start]
        high = [
            min(s + n, dim) for s, n, dim in zip(start, size, self.shape, strict=True)
        ]
        if any(h <= lo for lo, h in zip(low, high, strict=True)):
            return crop, valid
        source = tuple(slice(lo, h) for lo, h in zip(low, high, strict=True))
        target = tuple(
            slice(lo - s, h - s) for lo, h, s in zip(low, high, start, strict=True)
        )
        crop[target] = amplitude[source]
        valid[target] = True if traces is None else traces[source[:2]][..., None]
        return crop, valid


def compute_stats(
    amplitude: np.ndarray,
    *,
    low: float = 0.5,
    high: float = 99.5,
    max_samples: int = 1_000_000,
    seed: int = 42,
) -> NormalizationStats:
    """Estimate robust statistics from finite, nonzero, randomly drawn voxels."""
    flat = np.asarray(amplitude).reshape(-1)
    if max_samples < flat.size:
        rng = np.random.default_rng(seed)
        flat = flat[rng.integers(0, flat.size, size=max_samples)]
    flat = flat[np.isfinite(flat) & (flat != 0.0)]
    return stats_from_values(flat, low=low, high=high)


def stats_from_values(
    values: np.ndarray, *, low: float, high: float
) -> NormalizationStats:
    """Return clipping percentiles, median and IQR of the given values."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("the volume has no usable voxels")
    clip_low, clip_high = np.percentile(values, [low, high])
    q25, median, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    return NormalizationStats(
        float(clip_low), float(clip_high), float(median), float(q75 - q25)
    )
