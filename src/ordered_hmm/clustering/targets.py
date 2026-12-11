"""Pseudo-labels for a whole survey and their files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ordered_hmm.clustering.features import prepare_features
from ordered_hmm.clustering.kmeans import kmeans_labels
from ordered_hmm.clustering.ordered_hmm import ordered_hmm_labels
from ordered_hmm.config import Config
from ordered_hmm.embedding import load_embeddings

METHODS = {"hmm": ordered_hmm_labels, "kmeans": kmeans_labels}


def build_labels(config: Config, init: str, method: str) -> Path:
    """Cluster the source embeddings of one initialization for every state count."""
    clustering = config.clustering()
    window = config.embedding()
    stride = tuple(
        (w - o) // p
        for w, o, p in zip(
            window.window, window.overlap, config.patch_size, strict=True
        )
    )
    embeddings, valid = load_embeddings(config.embedding_dir(init, "source"))
    tokens = prepare_features(embeddings, valid, stride, clustering)
    output = config.target_dir(init, method)
    output.mkdir(parents=True, exist_ok=True)
    for k in clustering.ks:
        np.save(output / f"labels_k{k}.npy", METHODS[method](tokens, k, clustering))
    return output


def load_labels(directory: Path, ks: Sequence[int]) -> dict[int, np.ndarray]:
    """Read pseudo-labels; -1 marks tokens without a label."""
    return {k: np.load(Path(directory) / f"labels_k{k}.npy") for k in ks}
