from __future__ import annotations

import numpy as np
import pytest

from ordered_hmm.clustering.features import ClusteringConfig, prepare_features
from ordered_hmm.clustering.kmeans import kmeans_labels
from ordered_hmm.clustering.ordered_hmm import ordered_hmm_labels

SETTINGS = ClusteringConfig(
    ks=(3,),
    edge_margin_tokens=(1, 1, 0),
    sample_tokens=2000,
    min_group_count=1,
    pca_components=4,
    minibatch_size=256,
    iterations=5,
)


@pytest.fixture(scope="module")
def tokens():
    """Three layers of 16 tokens; the shallow pattern returns at the bottom.

    The layers are multiples of the window stride of 8 tokens, because features are
    centered per position within a stride.
    """
    rng = np.random.default_rng(0)
    layer = np.arange(48) // 16
    pattern = np.where(np.arange(48) >= 44, 0, layer)
    noise = rng.normal(0, 0.05, (10, 9, 48, 12))
    embeddings = 5.0 * np.eye(3, 12)[pattern] + noise
    valid = np.ones((10, 9, 48), dtype=bool)
    valid[4, 4] = False
    features = prepare_features(
        embeddings.astype(np.float16), valid, (8, 8, 8), SETTINGS
    )
    return features, valid


def test_states_never_decrease_with_depth(tokens):
    features, valid = tokens
    labels = ordered_hmm_labels(features, 3, SETTINGS)
    inner = np.zeros_like(valid)
    inner[1:-1, 1:-1] = True
    np.testing.assert_array_equal(labels >= 0, valid & inner)
    traces = labels[(valid & inner).all(axis=2)]
    np.testing.assert_array_equal(
        traces, np.broadcast_to(np.arange(48) // 16, traces.shape)
    )


def test_kmeans_repeats_labels_where_the_pattern_repeats(tokens):
    features, valid = tokens
    labels = kmeans_labels(features, 3, SETTINGS)
    assert valid[2, 2].all()
    assert labels[2, 2, 0] == labels[2, 2, 47] != labels[2, 2, 40]
