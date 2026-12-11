"""Seismic sections, interpretations and predictions shown in the figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ordered_hmm.checkpoint import load_checkpoint
from ordered_hmm.config import Config
from ordered_hmm.data.volume import SeismicVolume
from ordered_hmm.decoder.run import build_decoder, build_task, load_tokens
from ordered_hmm.runtime import resolve_device
from ordered_hmm.surveys.parihaka import CHANNEL_CLASS

#: Every figure shows decoders trained with the large budget of the first layout.
LAYOUT, SIZE = 0, "large"
AXES = {"inline": 0, "crossline": 1}


@dataclass(frozen=True)
class SectionStyle:
    """Display range, axes and colors of one survey.

    ``crop`` gives the displayed ``(start, stop)`` along the section and in time, as
    array indices. Time is ``first_time + index * time_step``.
    """

    first_line: Mapping[str, int]
    crop: tuple[tuple[int, int], tuple[int, int]]
    first_time: float
    time_step: float
    x_ticks: Sequence[float]
    y_ticks: Sequence[float]
    tick_format: str
    labels: tuple[str, str]
    colors: Mapping[str, str]
    symmetric_stats: bool = False


STYLES = {
    "f3": SectionStyle(
        first_line={"inline": 100, "crossline": 300},
        crop=((0, 600), (16, 240)),
        first_time=0.0,
        time_step=0.005,
        x_ticks=(200, 400, 600),
        y_ticks=(0.3, 0.6, 0.9),
        tick_format="{:.1f}",
        labels=("Inline", "Time (s)"),
        colors={
            "Upper North Sea": "#235CA7",
            "Middle North Sea": "#7DB4D5",
            "Lower North Sea": "#DBF1F7",
            "Rijnland/Chalk": "#FEDB7C",
            "Scruff": "#FC783B",
            "Zechstein": "#D00A00",
        },
    ),
    "parihaka": SectionStyle(
        first_line={"inline": 1, "crossline": 1},
        crop=((0, 590), (0, 1006)),
        first_time=1,
        time_step=1,
        x_ticks=(100, 300, 500),
        y_ticks=(200, 400, 600, 800, 1000),
        tick_format="{:.0f}",
        labels=("Crossline index (Y)", "Sample index (Z)"),
        colors={"Non-channel": "#DBF1F7", "Channel": "#D00A00"},
    ),
    "volve": SectionStyle(
        first_line={"inline": 9961, "crossline": 1961},
        crop=((0, 400), (552, 768)),
        first_time=0.004,
        time_step=0.004,
        x_ticks=(10050, 10200, 10350),
        y_ticks=(2.25, 2.50, 2.75, 3.00),
        tick_format="{:.2f}",
        labels=("Inline", "Time (s)"),
        colors={
            "Ty top": "#0072B2",
            "Shetland top": "#E69F00",
            "BCU": "#009E73",
            "Hugin top": "#CC79A7",
            "Hugin base": "#D55E00",
        },
        symmetric_stats=True,
    ),
}


class Section:
    """One vertical section with everything needed to draw its panels."""

    def __init__(
        self, config: Config, domain: str, line: int, device: str | None = None
    ) -> None:
        self.config = config
        self.style = STYLES[config.survey]
        self.axis = AXES[domain]
        self.index = line - self.style.first_line[domain]
        self.device = resolve_device(device)
        self.task = None
        amplitude = np.load(config.data_dir / "amplitude.npy", mmap_mode="r")
        self.limit = _amplitude_limit(config, amplitude, self.style.symmetric_stats)
        (left, right), (top, bottom) = self.style.crop
        other = "crossline" if domain == "inline" else "inline"
        self.x = np.arange(left, right) + self.style.first_line[other]
        self.time = (
            self.style.first_time + np.arange(top, bottom) * self.style.time_step
        )
        self.amplitude = self.crop(amplitude)

    @property
    def is_horizon(self) -> bool:
        """Return whether interpretations are horizons instead of classes."""
        return self.config.survey == "volve"

    def crop(self, volume: np.ndarray) -> np.ndarray:
        """Return the displayed ``[time, trace]`` part of ``[X, Y, Z]`` values."""
        (left, right), (top, bottom) = self.style.crop
        return np.asarray(volume.take(self.index, axis=self.axis))[
            left:right, top:bottom
        ].T

    def crop_tokens(self, tokens: np.ndarray) -> np.ndarray:
        """Return the displayed part of token values at voxel resolution."""
        patch = self.config.patch_size
        (left, right), (top, bottom) = self.style.crop
        plane = tokens.take(self.index // patch[self.axis], axis=self.axis)
        plane = plane.repeat(patch[1 - self.axis], axis=0).repeat(patch[2], axis=1)
        return plane[left:right, top:bottom].T

    def reference(self) -> np.ndarray:
        """Return the interpretation: classes, or horizon samples ``[H, trace]``."""
        if self.is_horizon:
            return self._horizons(np.load(self.config.data_dir / "horizons.npy"))
        labels = self.crop(np.load(self.config.data_dir / "labels.npy", mmap_mode="r"))
        if self.config.survey == "parihaka":
            labels = labels == CHANNEL_CLASS
        return labels.astype(np.int8)

    def prediction(self, init: str, condition: str) -> np.ndarray:
        """Decode the tiles that this section crosses."""
        config = self.config
        tokens = load_tokens(config, config.embedding_dir(init, condition))
        if self.task is None:
            self.task = build_task(config, tokens[1], LAYOUT, SIZE)
        decoder = build_decoder(config, self.task.class_count)
        path = config.decoder_dir(init, condition, LAYOUT, SIZE) / "decoder.pt"
        decoder.load_state_dict(load_checkpoint(path)["model"])
        grid = self.task.grid
        starts = [
            s
            for s in grid.starts()
            if grid.core_slices(s)[self.axis].start
            <= self.index
            < grid.core_slices(s)[self.axis].stop
        ]
        values = self.task.predict(
            decoder.to(self.device), tokens, self.task.test_precision, starts
        )
        return self._horizons(values) if self.is_horizon else self.crop(values)

    def _horizons(self, samples: np.ndarray) -> np.ndarray:
        (left, right), (top, bottom) = self.style.crop
        values = samples.take(self.index, axis=self.axis + 1)[:, left:right]
        return np.where((values >= top) & (values < bottom), values, np.nan)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Return image edges as left, right, bottom, top."""
        dx, dt = (self.x[1] - self.x[0]) / 2, (self.time[1] - self.time[0]) / 2
        return self.x[0] - dx, self.x[-1] + dx, self.time[-1] + dt, self.time[0] - dt

    def draw_amplitude(self, ax: Axes, cmap: str = "seismic") -> None:
        """Draw the seismic amplitude."""
        self.draw_image(
            ax, self.amplitude, cmap=cmap, vmin=-self.limit, vmax=self.limit
        )

    def draw_interpretation(self, ax: Axes, values: np.ndarray) -> None:
        """Draw classes as an image or horizons as lines."""
        colors = list(self.style.colors.values())
        if self.is_horizon:
            times = self.style.first_time + values * self.style.time_step
            for horizon, color in zip(times, colors, strict=True):
                ax.plot(self.x, horizon, color=color, linewidth=1.15)
            return
        cmap = ListedColormap(colors)
        cmap.set_bad("#e2e2e2")
        self.draw_image(
            ax,
            np.ma.masked_less(values, 0),
            cmap=cmap,
            norm=BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors)),
        )

    def draw_image(self, ax: Axes, values: np.ndarray, **options: object) -> None:
        """Draw an image without resampling between traces or samples."""
        ax.imshow(
            values,
            extent=self.extent,
            aspect="auto",
            interpolation="nearest",
            **options,
        )

    def legend_handles(self) -> list:
        """Return one legend entry per class or horizon."""
        if self.is_horizon:
            return [
                Line2D([], [], color=color, linewidth=1.25, label=name)
                for name, color in self.style.colors.items()
            ]
        return [
            Patch(facecolor=color, edgecolor="0.4", linewidth=0.4, label=name)
            for name, color in self.style.colors.items()
        ]


def _amplitude_limit(config: Config, amplitude: np.ndarray, use_stats: bool) -> float:
    """Return the larger absolute value of the first and 99th percentiles."""
    if use_stats:
        stats = SeismicVolume.from_directory(config.data_dir).stats
        return max(abs(stats.clip_low), abs(stats.clip_high))
    index = np.random.default_rng(42).integers(0, amplitude.size, size=1_000_000)
    sample = amplitude[np.unravel_index(index, amplitude.shape)]
    return float(np.abs(np.percentile(sample, [1.0, 99.0])).max())
