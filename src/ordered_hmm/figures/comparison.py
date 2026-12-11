"""Figures 2, 3, 4 and 6: downstream predictions of several encoders."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ordered_hmm.figures.sections import Section

FONTS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
}
COLUMNS = {"mae": "MAE", "bt": "Barlow Twins", "random": "Random initialization"}
MAIN_ROWS = {"none": "Without HMM", "hmm_k6810": "With Ordered HMM"}
ABLATION_ROWS = {
    "kmeans": "k-means\n" + r"$\mathit{K} = 6, 8, 10$",
    "hmm_k6": "Single-resolution HMM\n" + r"$\mathit{K} = 6$",
    "hmm_k6810": "Multi-resolution HMM\n" + r"$\mathit{K} = 6, 8, 10$",
}
# Page geometry in inches.
WIDTH, PANEL = 7.0, 1.30
REFERENCE_X, PREDICTION_X, GAP = 0.48, 2.40, 0.16
SEPARATOR_X = 2.01


def panel_letter(ax: plt.Axes, letter: str) -> None:
    """Write a bold panel letter on a white box in the upper left corner."""
    ax.text(
        0.03,
        0.97,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        bbox={
            "boxstyle": "square,pad=0.15",
            "fc": "white",
            "ec": "none",
            "alpha": 0.85,
        },
        zorder=5,
    )


def draw_comparison(section: Section, *, ablation: bool = False) -> Figure:
    """Draw amplitude, interpretation and one prediction per encoder."""
    rows = ABLATION_ROWS if ablation else MAIN_ROWS
    height, bottoms = (4.94, (3.43, 1.87, 0.31)) if ablation else (3.78, (2.26, 0.70))
    style = section.style
    with plt.rc_context(FONTS):
        fig = plt.figure(figsize=(WIDTH, height), facecolor="white")

        def panel(x: float, y: float, letter: str, title: str | None) -> plt.Axes:
            ax = fig.add_axes((x / WIDTH, y / height, PANEL / WIDTH, PANEL / height))
            first_column = x == REFERENCE_X
            last_row = y == bottoms[-1] or (first_column and y == bottoms[1])
            ax.set_xticks(style.x_ticks)
            ax.set_yticks(
                style.y_ticks, [style.tick_format.format(t) for t in style.y_ticks]
            )
            ax.tick_params(labelbottom=last_row, labelleft=first_column, pad=2)
            if last_row:
                ax.set_xlabel(style.labels[0], labelpad=1.5)
            if first_column:
                ax.set_ylabel(style.labels[1], labelpad=2)
            if title:
                ax.set_title(title, fontsize=8, pad=3)
            panel_letter(ax, letter)
            return ax

        section.draw_amplitude(panel(REFERENCE_X, bottoms[0], "a", "Seismic amplitude"))
        section.draw_interpretation(
            panel(REFERENCE_X, bottoms[1], "b", "Ground truth"), section.reference()
        )
        letters = iter("cdefghijk")
        for y, (condition, label) in zip(bottoms, rows.items(), strict=True):
            for column, (init, name) in enumerate(COLUMNS.items()):
                x = PREDICTION_X + column * (PANEL + GAP)
                ax = panel(x, y, next(letters), name if y == bottoms[0] else None)
                section.draw_interpretation(ax, section.prediction(init, condition))
            fig.text(
                (2.18 if ablation else 2.23) / WIDTH,
                (y + PANEL / 2) / height,
                label,
                rotation=90,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
            )
        for ax in fig.axes:
            ax.set_xlim(section.x[0], section.x[-1])
            ax.set_ylim(section.time[-1], section.time[0])
        fig.add_artist(
            Line2D(
                [SEPARATOR_X / WIDTH] * 2,
                [bottoms[-1] / height, (bottoms[0] + PANEL) / height],
                transform=fig.transFigure,
                color="0.75",
                linewidth=0.6,
            )
        )
        _legend(fig, section, ablation, (bottoms[-1] + PANEL - 0.12) / height)
        fig.canvas.draw()
    return fig


def _legend(fig: Figure, section: Section, ablation: bool, top: float) -> None:
    handles = section.legend_handles()
    if ablation:
        place = {
            "loc": "upper left",
            "bbox_to_anchor": (REFERENCE_X / WIDTH, top),
            "borderaxespad": 0,
            "labelspacing": 0.55,
        }
    else:
        place = {
            "loc": "lower center",
            "bbox_to_anchor": (0.5, 0.015),
            "ncol": 3 if section.config.survey == "f3" else len(handles),
        }
    fig.legend(
        handles=handles,
        frameon=False,
        fontsize=7.5,
        handlelength=1.35,
        handleheight=0.9,
        columnspacing=1.4,
        handletextpad=0.48,
        **place,
    )


def save_figure(fig: Figure, output: Path) -> list[Path]:
    """Write a 600 dpi PNG and a PDF with embedded fonts."""
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [output.with_suffix(suffix) for suffix in (".png", ".pdf")]
    with plt.rc_context(FONTS):
        for path in paths:
            fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)
    return paths


def boundaries(ax: plt.Axes, section: Section, classes: np.ndarray) -> None:
    """Outline the interpreted classes."""
    levels = np.arange(0.5, len(section.style.colors) - 1)
    ax.contour(
        section.x, section.time, classes, levels=levels, colors="black", linewidths=0.55
    )
