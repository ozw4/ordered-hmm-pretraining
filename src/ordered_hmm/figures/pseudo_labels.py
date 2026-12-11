"""Figure 5: ordered HMM states next to downstream predictions."""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from ordered_hmm.clustering.targets import load_labels
from ordered_hmm.config import CONDITIONS
from ordered_hmm.figures.comparison import FONTS, boundaries, panel_letter
from ordered_hmm.figures.sections import Section

ROWS = {"mae": "MAE", "random": "Random"}
PREDICTIONS = {"none": "{}, no HMM", "hmm_k6810": "{} + HMM"}
METHOD, STATE_COUNTS = CONDITIONS["hmm_k6810"]


def state_cmap(k: int) -> ListedColormap:
    """Return ordered colors from shallow (blue) to deep (red)."""
    return ListedColormap(colormaps["RdYlBu_r"]((np.arange(k) + 0.5) / k))


def trim_to_labels(section: Section) -> dict[str, dict[int, np.ndarray]]:
    """Restrict a section to the box without excluded edges and return its states."""
    labels = {
        init: load_labels(section.config.target_dir(init, METHOD), STATE_COUNTS)
        for init in ROWS
    }
    valid = np.all(
        [
            section.crop_tokens(v) >= 0
            for by_k in labels.values()
            for v in by_k.values()
        ],
        axis=0,
    )
    depth, trace = (np.flatnonzero(valid.any(axis=axis)) for axis in (1, 0))
    if not valid[depth[0] : depth[-1] + 1, trace[0] : trace[-1] + 1].all():
        raise ValueError("pseudo-labels have gaps inside this section")
    (left, _), (top, _) = section.style.crop
    crop = (
        (left + int(trace[0]), left + int(trace[-1]) + 1),
        (top + int(depth[0]), top + int(depth[-1]) + 1),
    )
    section.style = replace(section.style, crop=crop)
    section.x = section.x[trace[0] : trace[-1] + 1]
    section.time = section.time[depth[0] : depth[-1] + 1]
    section.amplitude = section.amplitude[
        depth[0] : depth[-1] + 1, trace[0] : trace[-1] + 1
    ]
    return {
        init: {k: section.crop_tokens(v) for k, v in by_k.items()}
        for init, by_k in labels.items()
    }


def draw_pseudo_labels(section: Section) -> Figure:
    """Draw states for every K and predictions with and without HMM pretraining."""
    states = trim_to_labels(section)
    reference = section.reference()
    sizes = {"xtick.labelsize": 6.5, "ytick.labelsize": 6.5}
    with plt.rc_context({**FONTS, **sizes}):
        fig, axes = plt.subplots(
            2, 6, figsize=(180 / 25.4, 125 / 25.4), sharex=True, sharey=True
        )
        fig.subplots_adjust(
            left=0.075, right=0.99, top=0.94, bottom=0.225, hspace=0.3, wspace=0.1
        )
        section.draw_amplitude(axes[0, 0])
        section.draw_interpretation(axes[1, 0], reference)
        titles = [["Seismic amplitude"], ["Interpreted facies"]]
        for row, (init, name) in enumerate(ROWS.items()):
            for column, k in enumerate(STATE_COUNTS, start=1):
                ax = axes[row, column]
                section.draw_amplitude(ax, "gray")
                section.draw_image(
                    ax,
                    states[init][k],
                    cmap=state_cmap(k),
                    norm=BoundaryNorm(np.arange(k + 1) - 0.5, k),
                    alpha=0.6,
                )
                titles[row].append(f"{name} · K = {k}")
            for column, (condition, title) in enumerate(PREDICTIONS.items(), start=4):
                section.draw_interpretation(
                    axes[row, column], section.prediction(init, condition)
                )
                titles[row].append(title.format(name))
        for number, ax in enumerate(axes.flat):
            if number:
                boundaries(ax, section, reference)
            ax.set_title(titles[number // 6][number % 6], fontsize=7.5, pad=3)
            panel_letter(ax, "abcdefghijkl"[number])
            ax.tick_params(length=2)
        left, right, bottom, top = section.extent
        axes[0, 0].set(xlim=(left, right), ylim=(bottom, top))
        axes[0, 0].set_xticks((300, 450, 600))
        axes[0, 0].set_yticks(section.style.y_ticks)
        for ax in axes[1]:
            ax.set_xlabel(section.style.labels[0], fontsize=7.5, labelpad=1)
        for ax in axes[:, 0]:
            ax.set_ylabel(section.style.labels[1], fontsize=7.5, labelpad=1)
        fig.legend(
            handles=section.legend_handles(),
            loc="upper center",
            bbox_to_anchor=(0.53, axes[1, 0].get_position().y0 - 0.068),
            ncol=6,
            frameon=False,
            fontsize=6.5,
            handlelength=1.2,
            columnspacing=0.9,
        )
        for column, k in enumerate(STATE_COUNTS, start=1):
            box = axes[1, column].get_position()
            bar = fig.colorbar(
                plt.cm.ScalarMappable(
                    BoundaryNorm(np.arange(k + 1) - 0.5, k), state_cmap(k)
                ),
                cax=fig.add_axes(
                    (box.x0 + 0.1 * box.width, 0.055, 0.8 * box.width, 0.017)
                ),
                orientation="horizontal",
                ticks=[0, k - 1],
            )
            bar.ax.set_xticklabels(["0 (top)", f"{k - 1} (base)"])
            bar.ax.tick_params(length=1.5)
            bar.outline.set_linewidth(0.5)
            bar.ax.set_title(f"HMM state, K = {k}", fontsize=6.5, pad=2)
        fig.canvas.draw()
    return fig
