from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ordered_hmm.config import load_config
from ordered_hmm.decoder.classification import classification_metrics
from ordered_hmm.decoder.horizons import HorizonTask
from ordered_hmm.decoder.tiles import TileGrid
from ordered_hmm.losses import ordered_state_loss
from ordered_hmm.pretrain import loop, run

from .conftest import layered_amplitude


def test_interrupted_pretraining_continues_identically(
    tmp_path, config_dir, monkeypatch
):
    data = tmp_path / "data/f3"
    data.mkdir(parents=True)
    amplitude = layered_amplitude()
    np.save(data / "amplitude.npy", amplitude)
    from ordered_hmm.data.volume import compute_stats

    compute_stats(amplitude).save(data / "stats.json")

    def config(name):
        roots = {"data_root": tmp_path / "data", "run_root": tmp_path / name}
        return load_config("f3", config_dir=config_dir, **roots)

    complete = run.pretrain_mae(config("complete"), device="cpu")
    save_state = loop._save_state

    def stop_after_saving(*args):
        save_state(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(loop, "_save_state", stop_after_saving)
    with pytest.raises(KeyboardInterrupt):
        run.pretrain_mae(config("resumed"), device="cpu")
    monkeypatch.setattr(loop, "_save_state", save_state)
    resumed = run.pretrain_mae(config("resumed"), device="cpu")

    expected, actual = (torch.load(p)["model"] for p in (complete, resumed))
    for name, value in expected.items():
        assert torch.equal(value, actual[name]), name
    log = [json.loads(x) for x in resumed.with_suffix(".jsonl").open()]
    assert [entry["epoch"] for entry in log] == [1, 2]


def test_usage_penalty_acts_only_below_the_entropy_floor():
    def loss(logits, weight):
        targets = {2: torch.tensor([[0, 1]])}
        return ordered_state_loss(
            {2: logits},
            targets,
            torch.ones(1, 2, dtype=torch.bool),
            usage_weight=weight,
            entropy_floor_fraction=0.5,
        )["loss"]

    balanced = torch.tensor([[[4.0, 0.0], [0.0, 4.0]]])
    collapsed = torch.tensor([[[9.0, 0.0], [9.0, 0.0]]])
    assert loss(balanced, 1.0) == loss(balanced, 0.0)
    assert loss(collapsed, 1.0) > loss(collapsed, 0.0)


def test_binary_metrics_describe_the_positive_class():
    metrics = classification_metrics(np.array([[90, 5], [3, 2]]))
    assert metrics["iou"] == pytest.approx(2 / 10)
    assert metrics["f1"] == pytest.approx(4 / 12)


def test_fractional_pick_is_shared_between_two_samples():
    samples = np.full((1, 8, 8), 100 + 2.25, dtype=np.float32)
    masks = {"train": np.ones((1, 8, 8), dtype=bool)}
    grid = TileGrid((8, 8, 8), (8, 8, 8), (1, 1, 1), (0, 0, 0))
    task = HorizonTask(grid, 100, samples, masks, ("top",), "float32")
    targets = task.targets("train", (0, 0, 0))
    probability = torch.full((8,), 1e-6)
    probability[2], probability[3] = 0.75, 0.25
    logits = probability.log().expand(1, 1, 8, 8, 8)
    entropy = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    assert float(task.loss(logits, targets)) == pytest.approx(entropy, abs=1e-4)
