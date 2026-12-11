"""Configuration loading, paths and the experimental conditions of the paper."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from ordered_hmm.clustering.features import ClusteringConfig
from ordered_hmm.data.datasets import CropConfig
from ordered_hmm.data.preprocessing import PreprocessingConfig
from ordered_hmm.embedding import EmbeddingConfig
from ordered_hmm.models.vit import AmplitudeMAE3D

SURVEYS = ("f3", "parihaka", "volve")
INITIALIZATIONS = ("random", "mae", "bt")
#: Pseudo-label conditions and their prediction heads; ``none`` has no labels.
CONDITIONS: dict[str, tuple[str, tuple[int, ...]] | None] = {
    "none": None,
    "kmeans": ("kmeans", (6, 8, 10)),
    "hmm_k6": ("hmm", (6,)),
    "hmm_k6810": ("hmm", (6, 8, 10)),
}
SIZES = ("small", "medium", "large")


@dataclass(frozen=True)
class Config:
    """Merged settings of one survey and the locations of data and runs."""

    survey: str
    settings: Mapping
    data_root: Path
    run_root: Path

    def __getitem__(self, key: str):
        """Return one top-level settings section."""
        return self.settings[key]

    @property
    def data_dir(self) -> Path:
        """Directory of prepared arrays."""
        return self.data_root / self.survey

    @property
    def run_dir(self) -> Path:
        """Directory of checkpoints, embeddings, labels and decoder runs."""
        return self.run_root / self.survey

    @property
    def patch_size(self) -> tuple[int, int, int]:
        """Return voxels per token."""
        return tuple(self["model"]["patch_size"])

    def preprocessing(self) -> PreprocessingConfig:
        """Return amplitude preprocessing settings."""
        return PreprocessingConfig(**self["preprocessing"])

    def crops(self) -> CropConfig:
        """Return pretraining crop settings."""
        crop = self["crop"]
        return CropConfig(
            crop_size=tuple(crop["crop_size"]),
            patch_size=self.patch_size,
            min_valid_fraction=crop["min_valid_fraction"],
            max_attempts=crop["max_attempts"],
            preprocessing=self.preprocessing(),
        )

    def embedding(self) -> EmbeddingConfig:
        """Return sliding-window extraction settings."""
        return EmbeddingConfig(**_tuples(self["embedding"]))

    def clustering(self) -> ClusteringConfig:
        """Return pseudo-label settings."""
        return ClusteringConfig(**_tuples(self["clustering"]), seed=self["seed"])

    def build_encoder(self) -> AmplitudeMAE3D:
        """Construct a randomly initialized encoder with its MAE decoder."""
        return AmplitudeMAE3D(**_tuples(self["model"]))

    def source_checkpoint(self, init: str) -> Path:
        """Return the encoder that produces pseudo-labels and starts their training."""
        return self.run_dir / "encoders" / init / "source.pt"

    def checkpoint(self, init: str, condition: str) -> Path:
        """Return the encoder evaluated for one initialization and condition.

        Without pseudo-labels, MAE is evaluated after its matched continuation;
        Barlow Twins and random initialization are evaluated unchanged.
        """
        if condition == "none" and init != "mae":
            return self.source_checkpoint(init)
        name = "continued" if condition == "none" else condition
        return self.run_dir / "encoders" / init / f"{name}.pt"

    def embedding_dir(self, init: str, condition: str) -> Path:
        """Return the embedding directory; ``source`` selects the label source."""
        if condition == "none" and init != "mae":
            condition = "source"
        return self.run_dir / "embeddings" / init / condition

    def target_dir(self, init: str, method: str) -> Path:
        """Return the directory with ``labels_k*.npy``."""
        return self.run_dir / "targets" / init / method

    def decoder_dir(self, init: str, condition: str, layout: int, size: str) -> Path:
        """Return the directory of one downstream decoder fit."""
        return self.run_dir / "decoders" / init / condition / f"{size}_{layout:03d}"


def load_config(
    survey: str,
    *,
    config_dir: Path | str = "configs",
    data_root: Path | str = "data",
    run_root: Path | str = "runs",
) -> Config:
    """Merge ``common.yaml`` with the file of one survey."""
    if survey not in SURVEYS:
        raise ValueError(f"unknown survey {survey!r}; choose from {SURVEYS}")
    merged: dict = {}
    for name in ("common", survey):
        text = (Path(config_dir) / f"{name}.yaml").read_text()
        merged = _merge(merged, yaml.safe_load(text) or {})
    return Config(survey, merged, Path(data_root), Path(run_root))


def _tuples(settings: Mapping) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()}


def _merge(base: Mapping, update: Mapping) -> dict:
    merged = copy.deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged
