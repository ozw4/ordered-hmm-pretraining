"""Tables 2 and 3: test metrics averaged over the five spatial layouts."""

from __future__ import annotations

import json
from collections.abc import Iterable

import numpy as np

from ordered_hmm.config import SIZES, Config

INITS = ("mae", "bt", "random")
TABLES = {2: ("none", "hmm_k6810"), 3: ("kmeans", "hmm_k6", "hmm_k6810")}
#: Metric key, heading and display factor for each survey.
METRICS = {
    "f3": (("iou", "mIoU (%)", 100), ("f1", "Macro-F1 (%)", 100)),
    "parihaka": (("iou", "Channel IoU (%)", 100), ("f1", "Channel F1 (%)", 100)),
    "volve": (
        ("mae", "Mean abs. error (samples)", 1),
        ("within2", "Within ±2 samples (%)", 100),
    ),
}


def layout_mean(
    config: Config, init: str, condition: str, size: str, key: str
) -> float:
    """Average one test metric; NaN unless every layout has been decoded."""
    values = []
    for layout in range(len(config["labels"]["layouts"])):
        path = config.decoder_dir(init, condition, layout, size) / "metrics.json"
        if not path.exists():
            return float("nan")
        values.append(json.loads(path.read_text())["test"][key])
    return float(np.mean(values))


def format_table(configs: Iterable[Config], number: int) -> str:
    """Return one table of the paper as Markdown; missing results are dashes."""
    columns = [(init, condition) for init in INITS for condition in TABLES[number]]
    header = ["Survey", "Metric", "Labels", *(f"{i} / {c}" for i, c in columns)]
    lines = [header, ["---"] * len(header)]
    for config in configs:
        for key, name, factor in METRICS[config.survey]:
            for size in SIZES:
                means = [layout_mean(config, i, c, size, key) for i, c in columns]
                cells = ["–" if np.isnan(m) else f"{m * factor:.2f}" for m in means]
                lines.append([config.survey, name, size, *cells])
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)
