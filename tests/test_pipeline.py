"""Run every stage of the command line on a synthetic survey."""

from __future__ import annotations

import json

import numpy as np

from ordered_hmm import config as settings
from ordered_hmm.cli import main
from ordered_hmm.figures import sections


def test_all_stages_connect(tmp_path, config_dir, f3_raw, monkeypatch, capsys):
    monkeypatch.setitem(settings.CONDITIONS, "kmeans", ("kmeans", (2, 3)))
    monkeypatch.setitem(settings.CONDITIONS, "hmm_k6", ("hmm", (2,)))
    monkeypatch.setitem(settings.CONDITIONS, "hmm_k6810", ("hmm", (2, 3)))
    roots = ["--config-dir", str(config_dir), "--data-root", str(tmp_path / "data")]
    roots += ["--run-root", str(tmp_path / "runs")]

    def stage(*arguments, device=True):
        cpu = ["--device", "cpu"] if device else []
        main([*arguments, *roots, *cpu])

    f3 = ("--survey", "f3")
    stage("prepare", *f3, "--raw", str(f3_raw), device=False)
    stage("pretrain", "random", *f3)
    stage("pretrain", "mae", *f3)
    stage("pretrain", "bt", *f3)
    stage("pretrain", "mae-continue", *f3)
    for init in ("random", "mae", "bt"):
        stage("embed", *f3, "--init", init, "--condition", "source")
        for method in ("hmm", "kmeans"):
            stage("targets", method, *f3, "--init", init, device=False)
        for condition in settings.CONDITIONS:
            encoder = (*f3, "--init", init, "--condition", condition)
            if condition != "none":
                stage("pretrain", "ordered", *encoder)
            stage("embed", *encoder)
            layouts = ("--layout", "0")
            stage("decode", *encoder, "--size", "large", *layouts)

    runs = tmp_path / "runs/f3"
    metrics = json.loads(
        (runs / "decoders/mae/none/large_000/metrics.json").read_text()
    )
    assert 0.0 <= metrics["test"]["iou"] <= 1.0
    embeddings = {
        condition: np.load(runs / f"embeddings/mae/{condition}/embeddings.npy")
        for condition in ("source", "none", "hmm_k6810")
    }
    assert not np.array_equal(embeddings["source"], embeddings["none"])
    assert not np.array_equal(embeddings["source"], embeddings["hmm_k6810"])

    style = sections.STYLES["f3"]
    small = {"first_line": {"inline": 0, "crossline": 0}, "crop": ((0, 48), (0, 64))}
    ticks = {"x_ticks": (10, 30), "y_ticks": (0.1, 0.2)}
    monkeypatch.setitem(
        sections.STYLES, "f3", type(style)(**{**vars(style), **small, **ticks})
    )
    for number in ("2", "6"):
        stage("figure", number, "--line", "14")
        assert (tmp_path / f"runs/figures/figure{number}.pdf").stat().st_size > 0
    capsys.readouterr()
    stage("table", "2", *f3, device=False)
    table = capsys.readouterr().out
    assert table.count("–") == 36, "means need all five layouts"
