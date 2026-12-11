"""Unordered k-means labels, the control without vertical ordering."""

from __future__ import annotations

import numpy as np

from ordered_hmm.clustering.features import ClusteringConfig, TokenFeatures, fit_kmeans


def kmeans_labels(
    tokens: TokenFeatures, k: int, config: ClusteringConfig
) -> np.ndarray:
    """Return k-means labels on the token grid; unsupervised tokens are -1."""
    model = fit_kmeans(tokens.sample, k, config)
    labels = np.full(int(np.prod(tokens.grid)), -1, dtype=np.int32)
    for start in range(0, tokens.indices.size, config.chunk_size):
        part = slice(start, start + config.chunk_size)
        labels[tokens.indices[part]] = model.predict(tokens.features[part])
    return labels.reshape(tokens.grid)
