"""Token sampling, position residualization, normalization and PCA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from ordered_hmm.data.volume import XYZ


@dataclass(frozen=True)
class ClusteringConfig:
    """Feature preparation, k-means and ordered-state settings."""

    ks: tuple[int, ...] = (6, 8, 10)
    edge_margin_tokens: XYZ = (8, 8, 0)
    sample_tokens: int = 1_000_000
    min_group_count: int = 32
    pca_components: int = 64
    minibatch_size: int = 8192
    chunk_size: int = 65_536
    iterations: int = 10
    same_cost: float = 0.03
    advance_cost: float = 0.0
    initial_weight: float = 0.25
    terminal_weight: float = 0.25
    seed: int = 42


@dataclass(frozen=True)
class TokenFeatures:
    """Prepared features of all supervised tokens and of the fitting sample."""

    grid: XYZ
    indices: np.ndarray
    features: np.ndarray
    sample: np.ndarray
    sample_depth: np.ndarray


class PhaseResidualizer:
    """Remove the mean offset of each token position within the window stride.

    Tokens whose coordinates agree modulo the extraction stride share a position
    in the overlapping windows and therefore a systematic feature offset.
    """

    def __init__(self, grid: XYZ, stride: XYZ, min_count: int) -> None:
        self.grid = grid
        self.stride = stride
        self.min_count = min_count

    def groups(self, indices: np.ndarray) -> np.ndarray:
        """Return the position group of flattened token indices."""
        x, y, z = np.unravel_index(indices, self.grid)
        sx, sy, sz = self.stride
        return ((x % sx) * sy + y % sy) * sz + z % sz

    def fit(self, features: np.ndarray, indices: np.ndarray) -> PhaseResidualizer:
        """Estimate group means; small groups fall back to the global mean."""
        groups = self.groups(indices)
        size = int(np.prod(self.stride))
        sums = np.zeros((size, features.shape[1]), dtype=np.float64)
        overall = np.zeros(features.shape[1], dtype=np.float64)
        for start in range(0, len(features), 65_536):
            chunk = features[start : start + 65_536]
            np.add.at(sums, groups[start : start + 65_536], chunk)
            overall += chunk.sum(axis=0, dtype=np.float64)
        counts = np.bincount(groups, minlength=size)
        self.mean = (overall / len(features)).astype(np.float32)
        means = np.broadcast_to(self.mean, sums.shape).copy()
        trusted = counts >= self.min_count
        means[trusted] = sums[trusted] / counts[trusted, None]
        self.group_means = means.astype(np.float32, copy=False)
        return self

    def transform(self, features: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Subtract group means and add back the global mean."""
        result = features - self.group_means[self.groups(indices)]
        result += self.mean
        return result


def supervised_tokens(valid_tokens: np.ndarray, margin: XYZ) -> np.ndarray:
    """Exclude survey-edge tokens from the valid token mask."""
    if any(2 * m >= n for m, n in zip(margin, valid_tokens.shape, strict=True)):
        raise ValueError(
            f"edge margin {margin} leaves no token in {valid_tokens.shape}"
        )
    mask = np.zeros_like(valid_tokens)
    inner = zip(margin, valid_tokens.shape, strict=True)
    mask[tuple(slice(m, n - m) for m, n in inner)] = True
    return mask & valid_tokens


def prepare_features(
    embeddings: np.ndarray,
    valid_tokens: np.ndarray,
    stride: XYZ,
    config: ClusteringConfig,
) -> TokenFeatures:
    """Fit the feature transform on a token sample and apply it to all tokens."""
    grid = valid_tokens.shape
    flat = embeddings.reshape(-1, embeddings.shape[-1])
    indices = np.flatnonzero(supervised_tokens(valid_tokens, config.edge_margin_tokens))
    if indices.size == 0:
        raise ValueError("no token is available for clustering")
    rng = np.random.default_rng(config.seed)
    count = min(config.sample_tokens, indices.size)
    chosen = indices[np.sort(rng.choice(indices.size, size=count, replace=False))]

    sample = np.asarray(flat[chosen], dtype=np.float32)
    residualizer = PhaseResidualizer(grid, stride, config.min_group_count)
    residualizer.fit(sample, chosen)
    sample = residualizer.transform(sample, chosen)
    pipeline = Pipeline(
        [
            ("normalizer", Normalizer(norm="l2")),
            ("pca", PCA(config.pca_components, random_state=config.seed)),
        ]
    ).fit(sample)

    features = np.empty((indices.size, config.pca_components), dtype=np.float32)
    for start in range(0, indices.size, config.chunk_size):
        part = indices[start : start + config.chunk_size]
        chunk = residualizer.transform(np.asarray(flat[part], dtype=np.float32), part)
        features[start : start + config.chunk_size] = pipeline.transform(chunk)
    return TokenFeatures(
        grid=grid,
        indices=indices,
        features=features,
        sample=np.asarray(pipeline.transform(sample), dtype=np.float32),
        sample_depth=np.unravel_index(chosen, grid)[2],
    )


def fit_kmeans(
    features: np.ndarray, k: int, config: ClusteringConfig
) -> MiniBatchKMeans:
    """Fit seeded mini-batch k-means."""
    return MiniBatchKMeans(
        n_clusters=k,
        random_state=config.seed,
        batch_size=config.minibatch_size,
        n_init="auto",
        reassignment_ratio=0.0,
    ).fit(features)
