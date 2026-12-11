"""Volve: five horizons interpreted from the picks on a few sections."""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import segyio

from ordered_hmm.data.volume import stats_from_values
from ordered_hmm.decoder.horizons import HorizonTask
from ordered_hmm.decoder.tiles import TileGrid, expand_tokens
from ordered_hmm.surveys.layouts import Layouts

SEISMIC_FILE = "ST10010ZC11_PZ_PSDM_KIRCH_FULL_T.MIG_FIN.POST_STACK.3D.JS-017536.segy"
INTERPRETATION_FILE = "Volve_Geophysical_Interpretations.zip"
HORIZON_FOLDER = "Geophysical_Interpretations/Horizons/Horizons_TWT/Official_Horizons/"
#: Horizons from shallow to deep and their files in the interpretation archive.
HORIZON_FILES = {
    "ty_top": "Ty_Fm_Top+ST10010_Full+STAT+TIME.dat",
    "shetland_top": "SHETLAND_GP_Top+ST10010ZC11_Full+STAT+TIME.dat",
    "bcu": "BCU+ST10010ZC11_Full+STAT+TIME.dat",
    "hugin_top": "Hugin_Fm_Top+ST10010ZC11_Near_190314+STAT+TIME.dat",
    "hugin_base": "Hugin_Fm_Base+ST10010ZC11_Near_190314+STAT+TIME.dat",
}
HORIZONS = tuple(HORIZON_FILES)
#: Picks and traces of one bin may differ by coordinate rounding only (meters).
XY_TOLERANCE = 0.25


def prepare(raw: Path, output: Path) -> None:
    """Grid the ST10010 full-offset time volume and its five official horizons.

    Bins without a trace become NaN and are marked in ``valid_traces.npy``. Clipping
    limits come from every 32nd trace and every fourth sample, zeros included.
    """
    field = segyio.TraceField
    with segyio.open(
        str(raw / SEISMIC_FILE), strict=False, ignore_geometry=True
    ) as file:
        header = {
            name: np.asarray(file.attributes(key)[:], dtype=np.float64)
            for name, key in {
                "inline": field.INLINE_3D,
                "crossline": field.CROSSLINE_3D,
                "delay": field.DelayRecordingTime,
                "scalar": field.SourceGroupScalar,
                "x": field.CDP_X,
                "y": field.CDP_Y,
            }.items()
        }
        interval = file.bin[segyio.BinField.Interval] / 1000.0
        traces = np.asarray(file.trace.raw[:], dtype=np.float32)
    first = {name: int(header[name].min()) for name in ("inline", "crossline")}
    row = header["inline"].astype(np.int64) - first["inline"]
    column = header["crossline"].astype(np.int64) - first["crossline"]
    shape = (int(row.max()) + 1, int(column.max()) + 1)
    valid = np.zeros(shape, dtype=np.bool_)
    valid[row, column] = True
    if valid.sum() != len(traces):
        raise ValueError("several traces share one bin")
    amplitude = np.full((*shape, traces.shape[1]), np.nan, dtype=np.float32)
    amplitude[row, column] = traces
    scale = np.where(header["scalar"] < 0, -1.0 / header["scalar"], header["scalar"])
    xy = np.full((2, *shape), np.nan)
    xy[:, row, column] = header["x"] * scale, header["y"] * scale
    delay = np.full(shape, np.nan)
    delay[row, column] = header["delay"]
    horizons = np.full((len(HORIZONS), *shape), np.nan, dtype=np.float32)
    with zipfile.ZipFile(raw / INTERPRETATION_FILE) as archive:
        for h, name in enumerate(HORIZON_FILES.values()):
            picks = _read_picks(archive, HORIZON_FOLDER + name)
            i = picks[:, 0].astype(np.int64) - first["inline"]
            j = picks[:, 1].astype(np.int64) - first["crossline"]
            inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
            inside[inside] = valid[i[inside], j[inside]]
            i, j, picks = i[inside], j[inside], picks[inside]
            distance = np.hypot(*(picks[:, 2:4].T - xy[:, i, j]))
            if distance.max() > XY_TOLERANCE:
                raise ValueError(f"{name} does not match the seismic grid")
            sample = (picks[:, 4] - delay[i, j]) / interval
            in_time = (sample >= 0) & (sample <= traces.shape[1] - 1)
            horizons[h, i[in_time], j[in_time]] = sample[in_time]
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "amplitude.npy", amplitude)
    np.save(output / "valid_traces.npy", valid)
    np.save(output / "horizons.npy", horizons)
    stats_from_values(traces[::32, ::4].ravel(), low=1.0, high=99.0).save(
        output / "stats.json"
    )


def _read_picks(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    """Return rows of inline, crossline, x, y and two-way time in milliseconds."""
    rows = []
    with archive.open(member) as binary:
        text = io.TextIOWrapper(binary, encoding="utf-8", errors="replace", newline="")
        for fields in csv.reader(line for line in text if not line.startswith("#")):
            try:
                rows.append([float(value) for value in fields[:5]])
            except ValueError:  # textual header lines
                continue
    picks = np.array([r for r in rows if len(r) == 5 and np.isfinite(r).all()])
    if len(np.unique(picks[:, :2], axis=0)) != len(picks):
        raise ValueError(f"duplicate picks in {member}")
    return picks


def build_task(
    horizons: np.ndarray,
    valid_tokens: np.ndarray,
    grid: TileGrid,
    settings: Mapping,
    layout: int,
    size: str,
) -> HorizonTask:
    """Build the picks of one layout and budget.

    ``horizons`` contains fractional samples and NaN without a pick. ``grid`` and
    ``valid_tokens`` cover the decoded time window. A trace is used only if its whole
    token column is valid. Test traces carry all five horizons.
    """
    layouts = Layouts.from_settings(settings)
    start, stop = settings["window"]
    shape = horizons.shape[1:]
    picked = (horizons >= start) & (horizons < stop)
    usable = picked & expand_tokens(valid_tokens.all(axis=2), grid.patch[:2], shape)
    held_out = layouts.validation.mask(shape)
    reserved = layouts.reserved.mask(shape)
    train = layouts.train(layout, size).mask(shape)
    masks = {
        "train": usable & train & ~held_out,
        "validation": usable & held_out,
        "test": usable & picked.all(axis=0) & ~held_out & ~reserved,
    }
    return HorizonTask(
        grid,
        start,
        np.asarray(horizons, dtype=np.float32),
        masks,
        HORIZONS,
        test_precision="float16",
    )
