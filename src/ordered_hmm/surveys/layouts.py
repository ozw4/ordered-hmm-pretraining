"""Section lines that define training, validation and test labels.

Each survey has five layouts. Small, medium and large budgets use the first one, two
and four inlines and crosslines of a layout, so budgets are nested. Planes used by any
layout are excluded from the test set, which is therefore common to all fits.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

LINES_PER_SIZE = {"small": 1, "medium": 2, "large": 4}


@dataclass(frozen=True)
class Lines:
    """Array indices of inline and crossline sections, in order of use."""

    inline: tuple[int, ...]
    crossline: tuple[int, ...]

    def mask(self, shape: tuple[int, ...]) -> np.ndarray:
        """Return the traces ``[X, Y]`` that lie on any of the sections."""
        mask = np.zeros(shape[:2], dtype=np.bool_)
        mask[list(self.inline), :] = True
        mask[:, list(self.crossline)] = True
        return mask


@dataclass(frozen=True)
class Layouts:
    """Validation sections and the five training layouts."""

    validation: Lines
    training: tuple[Lines, ...]

    @classmethod
    def from_settings(cls, settings: Mapping) -> Layouts:
        """Convert the line numbers of a configuration to array indices."""
        first = settings["first_line"]

        def lines(entry: Mapping) -> Lines:
            return Lines(
                tuple(n - first["inline"] for n in entry["inline"]),
                tuple(n - first["crossline"] for n in entry["crossline"]),
            )

        return cls(
            lines(settings["validation"]), tuple(lines(e) for e in settings["layouts"])
        )

    def train(self, layout: int, size: str) -> Lines:
        """Return the sections of one layout and label budget."""
        n = LINES_PER_SIZE[size]
        lines = self.training[layout]
        return Lines(lines.inline[:n], lines.crossline[:n])

    @property
    def reserved(self) -> Lines:
        """Return every section that some layout uses for training."""
        return Lines(
            tuple(sorted({i for lines in self.training for i in lines.inline})),
            tuple(sorted({i for lines in self.training for i in lines.crossline})),
        )
