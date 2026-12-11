from __future__ import annotations

import numpy as np
import pytest
import segyio

from ordered_hmm.config import SIZES, load_config
from ordered_hmm.data.volume import SeismicVolume
from ordered_hmm.surveys import f3, parihaka, volve
from ordered_hmm.surveys.layouts import Layouts

from .conftest import REPOSITORY, layered_amplitude, layered_classes


def test_f3_parts_are_joined_and_rounded_as_in_the_paper(tmp_path, f3_raw):
    f3.prepare(f3_raw, tmp_path / "f3")
    amplitude, labels = layered_amplitude(), layered_classes()
    segyio.tools.from_array3D(str(tmp_path / "f3.sgy"), amplitude.copy(), format=1)
    with segyio.open(str(tmp_path / "f3.sgy")) as file:
        expected = segyio.tools.cube(file)
    prepared = np.load(tmp_path / "f3/amplitude.npy")
    np.testing.assert_array_equal(prepared[..., :-1], expected[..., :-1])
    assert (prepared != amplitude)[..., :-1].any() and not prepared[..., -1].any()
    prepared = np.load(tmp_path / "f3/labels.npy")
    np.testing.assert_array_equal(prepared[..., :-1], labels[..., :-1])
    assert not prepared[..., -1].any()


def test_volve_bins_picks_to_fractional_samples(tmp_path, volve_raw):
    raw, traces = volve_raw
    volve.prepare(raw, tmp_path / "volve")
    np.testing.assert_array_equal(np.load(tmp_path / "volve/amplitude.npy"), traces)
    valid = np.load(tmp_path / "volve/valid_traces.npy")
    assert valid.sum() == 29 and not valid[2, 3]
    horizons = np.load(tmp_path / "volve/horizons.npy")
    expected = np.broadcast_to(np.arange(5)[:, None, None] + 10.25, horizons.shape)
    np.testing.assert_array_equal(horizons[:, valid], expected[:, valid])
    assert np.isnan(horizons[:, 2, 3]).all()
    crop, mask = SeismicVolume.from_directory(tmp_path / "volve").read(
        (2, 2, 0), (2, 2, 4)
    )
    assert mask[:, :, 0].tolist() == [[True, False], [True, True]]
    np.testing.assert_array_equal(crop[1], traces[3, 2:4, :4])


def test_volve_rejects_picks_from_another_grid(tmp_path, volve_raw, monkeypatch):
    monkeypatch.setattr(volve, "XY_TOLERANCE", 0.05)
    with pytest.raises(ValueError, match="does not match the seismic grid"):
        volve.prepare(volve_raw[0], tmp_path / "volve")


def test_parihaka_moves_time_to_the_last_axis(tmp_path):
    amplitude = np.random.default_rng(0).normal(size=(6, 4, 5)).astype(np.float32)
    labels = np.random.default_rng(0).integers(1, 7, size=(6, 4, 5))
    np.savez(tmp_path / parihaka.SEISMIC_FILE, data=amplitude)
    np.savez(tmp_path / f"parihaka_{parihaka.LABEL_FILE}", labels=labels)
    parihaka.prepare(tmp_path, tmp_path / "out")
    prepared = np.load(tmp_path / "out/amplitude.npy")
    assert prepared.shape == (4, 5, 6)
    assert prepared[1, 2, 3] == amplitude[3, 1, 2]
    assert np.load(tmp_path / "out/labels.npy")[1, 2, 3] == labels[3, 1, 2]


@pytest.mark.parametrize(
    ("survey", "shape"),
    [("f3", (601, 901)), ("parihaka", (782, 590)), ("volve", (401, 720))],
)
def test_published_layouts_are_nested_and_held_out(survey, shape):
    settings = load_config(survey, config_dir=REPOSITORY / "configs")["labels"]
    layouts = Layouts.from_settings(settings)
    assert len(layouts.training) == 5
    reserved = layouts.reserved
    assert not set(reserved.inline) & set(layouts.validation.inline)
    assert not set(reserved.crossline) & set(layouts.validation.crossline)
    for layout in range(5):
        masks = [layouts.train(layout, size).mask(shape) for size in SIZES]
        assert not (masks[0] & ~masks[1]).any() and not (masks[1] & ~masks[2]).any()
        assert not (masks[2] & ~reserved.mask(shape)).any()
