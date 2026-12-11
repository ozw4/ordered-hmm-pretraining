"""Synthetic surveys and a small configuration; everything runs on the CPU."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
import segyio
import torch
import yaml

from ordered_hmm.surveys import volve

REPOSITORY = Path(__file__).resolve().parents[1]
SHAPE = (48, 40, 64)
torch.set_num_threads(1)  # the tensors are too small for more

SMALL = {
    "model": {
        "encoder_dim": 24,
        "encoder_depth": 2,
        "encoder_heads": 2,
        "decoder_dim": 24,
        "decoder_depth": 1,
        "decoder_heads": 2,
    },
    "crop": {"crop_size": [32, 32, 32]},
    "preprocessing": {"zero_time_radius": 2},
    "pretrain": {
        "samples_per_epoch": 4,
        "workers": 0,
        "mae": {"epochs": 2, "batch_size": 2},
        "mae_continue": {"epochs": 1, "batch_size": 2},
        "bt": {"epochs": 1, "batch_size": 2, "regions": 4, "projector_dim": 24},
        "ordered": {"epochs": 1, "batch_size": 2, "projection_dim": 8},
    },
    "embedding": {"window": [32, 32, 32], "overlap": [16, 16, 16]},
    "clustering": {
        "ks": [2, 3],
        "edge_margin_tokens": [1, 1, 0],
        "sample_tokens": 500,
        "min_group_count": 1,
        "pca_components": 4,
        "minibatch_size": 64,
        "iterations": 3,
    },
    "decoder": {
        "hidden_channels": [8, 8, 8],
        "core_tokens": [2, 2, 2],
        "epochs": 2,
        "steps_per_epoch": 3,
    },
}


def layered_classes(shape: tuple[int, int, int] = SHAPE) -> np.ndarray:
    """Return six dipping layers."""
    x, _, z = np.indices(shape)
    return np.clip((z + x // 8) // 11, 0, 5).astype(np.int16)


def layered_amplitude(shape: tuple[int, int, int] = SHAPE) -> np.ndarray:
    """Return reflections whose wavelength depends on the layer."""
    classes = layered_classes(shape)
    z = np.arange(shape[2])
    noise = np.random.default_rng(0).normal(0.0, 0.1, shape)
    return (np.sin(2 * np.pi * z / (4 + 2 * classes)) + noise).astype(np.float32)


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """Write the published settings of each survey, reduced to a tiny problem."""
    target = tmp_path / "configs"
    target.mkdir()
    common = yaml.safe_load((REPOSITORY / "configs/common.yaml").read_text())
    (target / "common.yaml").write_text(yaml.safe_dump(merge(common, SMALL)))
    lines = {"inline": [4, 12, 20, 28], "crossline": [3, 11, 19, 27]}
    f3_settings = {
        "labels": {
            "first_line": {"inline": 0, "crossline": 0},
            "validation": {"inline": [36], "crossline": [35]},
            "rows_per_class": {"small": 2, "medium": 3, "large": 4},
            "layouts": [lines] * 5,
        }
    }
    (target / "f3.yaml").write_text(yaml.safe_dump(f3_settings))
    return target


def merge(base: dict, update: dict) -> dict:
    """Return ``base`` with nested entries replaced."""
    out = dict(base)
    for key, value in update.items():
        nested = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = merge(out[key], value) if nested else value
    return out


@pytest.fixture
def f3_raw(tmp_path: Path) -> Path:
    """Write amplitude and labels in the three parts of the benchmark."""
    raw = tmp_path / "raw_f3"
    (raw / "train").mkdir(parents=True)
    (raw / "test_once").mkdir()
    cubes = {"seismic": layered_amplitude(), "labels": layered_classes()}
    for kind, cube in cubes.items():
        np.save(raw / f"test_once/test1_{kind}.npy", cube[:10, :30])
        np.save(raw / f"train/train_{kind}.npy", cube[10:, :30])
        np.save(raw / f"test_once/test2_{kind}.npy", cube[:, 30:])
    return raw


@pytest.fixture
def volve_raw(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Write five inlines and six crosslines with one missing trace, plus picks.

    Coordinates carry the SEG-Y scalar -100, the first sample lies at 4 ms, and every
    horizon has one pick outside the survey.
    """
    raw = tmp_path / "raw_volve"
    raw.mkdir()
    samples = 50
    traces = np.random.default_rng(1).normal(size=(5, 6, samples)).astype(np.float32)
    positions = [(i, j) for i in range(5) for j in range(6) if (i, j) != (2, 3)]
    spec = segyio.spec()
    spec.format, spec.sorting = 5, None
    spec.samples, spec.tracecount = np.arange(samples) * 4.0, len(positions)
    with segyio.create(str(raw / volve.SEISMIC_FILE), spec) as file:
        file.bin[segyio.BinField.Interval] = 4000
        for n, (i, j) in enumerate(positions):
            file.header[n] = {
                segyio.TraceField.INLINE_3D: 100 + i,
                segyio.TraceField.CROSSLINE_3D: 200 + j,
                segyio.TraceField.DelayRecordingTime: 4,
                segyio.TraceField.SourceGroupScalar: -100,
                segyio.TraceField.CDP_X: 100 * (1000 + 12 * i),
                segyio.TraceField.CDP_Y: 100 * (5000 + 12 * j),
            }
            file.trace[n] = traces[i, j]
    with zipfile.ZipFile(raw / volve.INTERPRETATION_FILE, "w") as archive:
        for h, name in enumerate(volve.HORIZON_FILES.values()):
            rows = ["# header", "99,200,988.0,5000.0,10.0"]
            rows += [
                f"{100 + i},{200 + j},{1000 + 12 * i}.1,{5000 + 12 * j}.0,"
                f"{4 + 4 * (10.25 + h)}"
                for i in range(5)
                for j in range(6)
            ]
            archive.writestr(volve.HORIZON_FOLDER + name, "\n".join(rows))
    traces[2, 3] = np.nan
    return raw, traces
