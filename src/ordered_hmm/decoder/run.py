"""Fit and test one downstream decoder of the paper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ordered_hmm.checkpoint import save_checkpoint
from ordered_hmm.config import Config
from ordered_hmm.decoder.fit import FitConfig, fit_decoder
from ordered_hmm.decoder.tiles import TileGrid
from ordered_hmm.embedding import load_embeddings
from ordered_hmm.models.decoder import VoxelDecoder3D
from ordered_hmm.runtime import (
    resolve_device,
    seed_everything,
    use_deterministic_kernels,
)
from ordered_hmm.surveys import f3, parihaka, volve

TASKS = {
    "f3": (f3.build_task, "labels.npy"),
    "parihaka": (parihaka.build_task, "labels.npy"),
    "volve": (volve.build_task, "horizons.npy"),
}


def load_tokens(config: Config, directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Open embeddings, restricted to the decoded time window if there is one."""
    embeddings, valid = load_embeddings(directory)
    if "window" in config["labels"]:
        start, stop = (n // config.patch_size[2] for n in config["labels"]["window"])
        embeddings, valid = embeddings[:, :, start:stop], valid[:, :, start:stop]
    return embeddings, valid


def build_task(config: Config, valid_tokens: np.ndarray, layout: int, size: str):
    """Build the downstream task of a survey for one layout and label budget."""
    build, filename = TASKS[config.survey]
    labels = np.load(config.data_dir / filename, mmap_mode="r")
    settings = config["decoder"]
    shape = labels.shape
    if "window" in config["labels"]:
        start, stop = config["labels"]["window"]
        shape = (*labels.shape[1:], stop - start)
    grid = TileGrid(
        shape,
        config.patch_size,
        tuple(settings["core_tokens"]),
        tuple(settings["halo_tokens"]),
    )
    return build(labels, valid_tokens, grid, config["labels"], layout, size)


def build_decoder(config: Config, class_count: int) -> VoxelDecoder3D:
    """Create the decoder from the fixed downstream seed."""
    seed_everything(config["decoder_seed"])
    return VoxelDecoder3D(
        embedding_dim=config["model"]["encoder_dim"],
        class_count=class_count,
        hidden_channels=config["decoder"]["hidden_channels"],
    )


def fit_config(config: Config) -> FitConfig:
    """Return the optimizer settings of a survey."""
    names = FitConfig.__dataclass_fields__
    return FitConfig(**{k: v for k, v in config["decoder"].items() if k in names})


def run_decoder(
    config: Config,
    init: str,
    condition: str,
    layout: int,
    size: str,
    device: str | None = None,
) -> dict:
    """Train on one layout, select by validation and score the common test set once."""
    output = config.decoder_dir(init, condition, layout, size)
    output.mkdir(parents=True, exist_ok=True)
    use_deterministic_kernels()
    tokens = load_tokens(config, config.embedding_dir(init, condition))
    task = build_task(config, tokens[1], layout, size)
    decoder = build_decoder(config, task.class_count).to(resolve_device(device))
    with (output / "history.jsonl").open("w") as history:

        def log(metrics: dict) -> None:
            history.write(json.dumps(metrics) + "\n")
            history.flush()

        state, validation = fit_decoder(
            task, decoder, tokens, fit_config(config), config["decoder_seed"], log
        )
    decoder.load_state_dict(state)
    test = task.evaluate(decoder, tokens, "test", task.test_precision)
    save_checkpoint(output / "decoder.pt", model=state, epoch=validation["epoch"])
    result = {
        "survey": config.survey,
        "init": init,
        "condition": condition,
        "layout": layout,
        "size": size,
        "train_labels": int(task.masks["train"].sum()),
        "validation": validation,
        "test": test,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.cuda.empty_cache()
    return result
