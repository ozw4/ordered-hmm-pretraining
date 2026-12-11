# Data

The surveys are not redistributed here. Download them from the sources below, put the
files of one survey into one directory, and run

```bash
ordered-hmm prepare --survey <f3|parihaka|volve> --raw <directory>
```

This writes `amplitude.npy`, `stats.json` and the interpretations to `data/<survey>/`.
Array axes are inline, crossline and time.

| Survey | Prepared shape | Interpretation |
| --- | --- | --- |
| F3 | 601 × 901 × 255 | `labels.npy`, classes 0–5 |
| Parihaka | 782 × 590 × 1006 | `labels.npy`, classes 1–6; the channel is class 5 |
| Volve | 401 × 720 × 850 | `horizons.npy`, fractional samples of five horizons |

## F3

Facies Classification Benchmark, Alaudah et al. (2019), version 1.0,
[doi:10.5281/zenodo.3755060](https://doi.org/10.5281/zenodo.3755060). Download
`data.zip` (MD5 `bc5932279831a95c0b244fd765376d85`) and unpack it. `prepare` finds the
files in subdirectories.

| Expected file | Inlines | Crosslines |
| --- | --- | --- |
| `train_seismic.npy`, `train_labels.npy` | 300–700 | 300–1000 |
| `test1_seismic.npy`, `test1_labels.npy` | 100–299 | 300–1000 |
| `test2_seismic.npy`, `test2_labels.npy` | 100–700 | 1001–1200 |

`prepare` joins the parts. The sections used for training, validation and testing are
those of the paper and not the split of the benchmark. The volume used in the paper had
passed through SEG-Y with IBM floating point numbers, and its last time sample was
blank. `prepare` repeats both, so that the result is identical. The blank sample is
neither used as a label nor scored.

Zenodo lists the record under the MIT License. The underlying survey is published by dGB
Earth Sciences under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) on
[TerraNubis](https://terranubis.com/datainfo/F3-Demo-2020).

## Parihaka

Jiang (2026), *Parihaka + Netherlands F3 (raw volumes + labels) for seismic facies
segmentation*, version 1,
[doi:10.17632/gnvyh3msrj.1](https://doi.org/10.17632/gnvyh3msrj.1). The record
redistributes the data of the AIcrowd
[Seismic Facies Identification Challenge](https://www.aicrowd.com/challenges/seismic-facies-identification-challenge).

| Expected file | Content |
| --- | --- |
| `data_train.npz` | array `data`, 1006 × 782 × 590 (time, inline, crossline) |
| `labels_train.npz` | array `labels` of the same shape |

`Parihaka_Data.zip` contains both files. The record also offers them one by one as
`parihaka_data_train.npz` and `parihaka_labels_train.npz`; `prepare` accepts either name.

The seismic data were provided by New Zealand Petroleum and Minerals. The labels,
*Labeled geological model of Parihaka seismic data for machine learning* by Chevron
U.S.A. Inc., are licensed under CC BY-SA 4.0 according to the
[organizers](https://public.3.basecamp.com/p/JyT276MM7krjYrMoLqLQ6xST) of the 2020 SEG
workshop that published them. The Mendeley record states CC BY 4.0 instead.

## Volve

Equinor (2018), Volve field data set,
[equinor.com/energy/volve-data-sharing](https://www.equinor.com/energy/volve-data-sharing).

| Expected file | Content |
| --- | --- |
| `ST10010ZC11_PZ_PSDM_KIRCH_FULL_T.MIG_FIN.POST_STACK.3D.JS-017536.segy` | full-offset stack of survey ST10010 in two-way time |
| `Volve_Geophysical_Interpretations.zip` | official interpretations; leave the archive packed |

The horizons are Ty top, Shetland top, BCU, Hugin top and Hugin base from
`Horizons_TWT/Official_Horizons`. Picks are assigned to traces by inline and crossline
number; `prepare` stops if their coordinates differ by more than 0.25 m. Twenty-six bins
without a trace are marked as invalid.

Equinor publishes the data under its own
[terms and conditions](https://cdn.equinor.com/files/h61q9gi9/global/de6532f6134b9a953f6c41bac47a0c055a3712d3.pdf).
They allow use and sharing, also of adapted material, if Equinor and the former Volve
license partners (ExxonMobil Exploration & Production Norway AS and Bayerngas Norge AS)
are credited and the terms are linked. The data may not be sold. The `license.txt` in the
interpretation archive still names a Creative Commons license instead.
