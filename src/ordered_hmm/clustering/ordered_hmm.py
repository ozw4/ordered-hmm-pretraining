"""Ordered hidden-state labels from segmental k-means with Viterbi decoding.

Each vertical trace is a left-to-right state sequence: the state stays the same or
advances by one with depth. Centers and state paths are updated in turn.
"""

from __future__ import annotations

import itertools

import numpy as np

from ordered_hmm.clustering.features import ClusteringConfig, TokenFeatures, fit_kmeans


def transition_costs(k: int, same_cost: float, advance_cost: float) -> np.ndarray:
    """Return ``[previous, next]`` costs that allow only staying or advancing."""
    costs = np.full((k, k), np.inf, dtype=np.float32)
    np.fill_diagonal(costs, np.float32(same_cost))
    costs[np.arange(k - 1), np.arange(1, k)] = np.float32(advance_cost)
    return costs.astype(np.float64)


def endpoint_costs(k: int, initial: float, terminal: float) -> tuple:
    """Return soft costs favoring the shallowest first and the deepest last state."""
    states = np.arange(k, dtype=np.float32)
    start = initial * states / float(k - 1)
    end = terminal * (float(k - 1) - states) / float(k - 1)
    return (
        start.astype(np.float32).astype(np.float64),
        end.astype(np.float32).astype(np.float64),
    )


def viterbi(
    emission: np.ndarray,
    transition: np.ndarray,
    initial: np.ndarray,
    terminal: np.ndarray,
) -> np.ndarray:
    """Return the minimum-cost state path; ties select the lower state."""
    emission = np.asarray(emission, dtype=np.float64)
    length, k = emission.shape
    states = np.arange(k)
    cost = emission[0] + initial
    back = np.zeros((length, k), dtype=np.int32)
    for t in range(1, length):
        candidates = cost[:, None] + transition
        back[t] = np.argmin(candidates, axis=0)
        cost = candidates[back[t], states] + emission[t]
    path = np.empty(length, dtype=np.int32)
    path[-1] = np.argmin(cost + terminal)
    for t in range(length - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def squared_distances(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return squared Euclidean distances ``[T, K]``.

    The norm expansion is fast but inexact. Distances whose rounding intervals
    overlap, and could therefore be misordered, are recomputed directly.
    """
    feature_norm = np.einsum("td,td->t", features, features, optimize=True)
    center_norm = np.einsum("kd,kd->k", centers, centers, optimize=True)
    scale = feature_norm[:, None] + center_norm[None, :]
    dtype = features.dtype
    costs = scale - np.asarray(2.0, dtype=dtype) * (features @ centers.T)
    tolerance = np.asarray(8.0, dtype=dtype) * np.finfo(dtype).eps
    bound = tolerance * features.shape[1] * scale
    order = np.argsort(costs - bound, axis=1, kind="stable")
    low = np.take_along_axis(costs - bound, order, axis=1)
    high = np.take_along_axis(costs + bound, order, axis=1)
    overlap = low[:, 1:] <= np.maximum.accumulate(high[:, :-1], axis=1)
    ranked = np.zeros(costs.shape, dtype=bool)
    ranked[:, 1:] |= overlap
    ranked[:, :-1] |= overlap
    ambiguous = np.zeros(costs.shape, dtype=bool)
    np.put_along_axis(ambiguous, order, ranked, axis=1)
    rows, columns = np.nonzero(ambiguous | (costs <= bound))
    if rows.size:
        difference = features[rows] - centers[columns]
        costs[rows, columns] = np.einsum(
            "pd,pd->p", difference, difference, optimize=True
        )
    return np.maximum(costs, 0.0)


def initialize_centers(
    tokens: TokenFeatures, k: int, config: ClusteringConfig
) -> np.ndarray:
    """Order k-means centers by the mean depth of their sampled tokens."""
    model = fit_kmeans(tokens.sample, k, config)
    labels = model.predict(tokens.sample)
    depth = [
        tokens.sample_depth[labels == state].mean()
        if np.any(labels == state)
        else np.inf
        for state in range(k)
    ]
    order = np.argsort(depth, kind="stable")
    return np.asarray(model.cluster_centers_, dtype=np.float32)[order]


def ordered_hmm_labels(
    tokens: TokenFeatures, k: int, config: ClusteringConfig
) -> np.ndarray:
    """Return ordered states on the token grid; unsupervised tokens are -1."""
    transition = transition_costs(k, config.same_cost, config.advance_cost)
    initial, terminal = endpoint_costs(k, config.initial_weight, config.terminal_weight)
    trace = tokens.indices // tokens.grid[2]
    bounds = [0, *(np.flatnonzero(np.diff(trace)) + 1), trace.size]

    def decode(centers: np.ndarray) -> np.ndarray:
        states = np.empty(trace.size, dtype=np.int32)
        for low, high in itertools.pairwise(bounds):
            emission = squared_distances(tokens.features[low:high], centers)
            states[low:high] = viterbi(emission, transition, initial, terminal)
        return states

    centers = initialize_centers(tokens, k, config)
    for _ in range(config.iterations):
        centers = update_centers(tokens.features, decode(centers), centers)
    labels = np.full(int(np.prod(tokens.grid)), -1, dtype=np.int32)
    labels[tokens.indices] = decode(centers)
    return labels.reshape(tokens.grid)


def update_centers(
    features: np.ndarray, states: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Return state means; a state without tokens keeps its previous center."""
    sums = np.zeros(centers.shape, dtype=np.float64)
    np.add.at(sums, states, features)
    counts = np.bincount(states, minlength=len(centers))
    updated = centers.copy()
    used = counts > 0
    updated[used] = (sums[used] / counts[used, None]).astype(np.float32)
    return updated
