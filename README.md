# Ordered HMM Pretraining

Code for the paper *Ordered Hidden Markov Model Pretraining for Self-Supervised 3D
Seismic Representation Learning*. It trains a 3D Vision Transformer on unlabeled seismic
volumes with pseudo-labels from a hidden Markov model (HMM) whose states can only
advance with depth, and evaluates the frozen encoder on three interpretation tasks:

| Survey | Task |
| --- | --- |
| F3, Netherlands | facies classification (six classes) |
| Parihaka, New Zealand | channel segmentation |
| Volve, Norway | interpretation of five horizons |

The repository contains everything needed to repeat the main experiments from public
data: data preparation, encoder pretraining, pseudo-labels, downstream decoders, tables
and figures. It contains no data, trained weights or result files. The preliminary
experiments in the appendix of the paper are not included.

## Method

1. A source encoder (random, masked autoencoder or Barlow Twins) turns the whole volume
   into token features.
2. An ordered HMM divides each vertical sequence into K = 6, 8 and 10 states from
   shallow to deep.
3. The last encoder block and three prototype heads learn to predict these states from
   local crops.
4. A small decoder is trained on the frozen features with a few labeled sections.

| Part | Location |
| --- | --- |
| Encoder, masked autoencoder, Barlow Twins, prototype heads, decoder | `src/ordered_hmm/models/` |
| Pseudo-labels: ordered HMM and k-means | `src/ordered_hmm/clustering/` |
| Pretraining objectives and loop | `src/ordered_hmm/pretrain/`, `losses.py` |
| Downstream training and metrics | `src/ordered_hmm/decoder/` |
| Data conversion and label layouts | `src/ordered_hmm/surveys/` |
| Tables and figures | `src/ordered_hmm/figures/` |
| All settings | `configs/` |

## Installation

Python 3.10 to 3.13 and an NVIDIA GPU are recommended. With
[uv](https://docs.astral.sh/uv/), the locked environment is installed by

```bash
uv sync
uv run ordered-hmm --help
```

Alternatively, run `pip install .` in an environment with PyTorch.

The tests use small synthetic volumes and need neither the surveys nor a GPU:

```bash
uv run pytest
```

## Use

[docs/data.md](docs/data.md) explains where to obtain the three surveys.
[docs/reproduce.md](docs/reproduce.md) lists the commands for every experiment.

```bash
ordered-hmm prepare --survey f3 --raw /path/to/f3
ordered-hmm pretrain mae --survey f3
ordered-hmm embed --survey f3 --init mae --condition source
ordered-hmm targets hmm --survey f3 --init mae
ordered-hmm pretrain ordered --survey f3 --init mae --condition hmm_k6810
ordered-hmm embed --survey f3 --init mae --condition hmm_k6810
ordered-hmm decode --survey f3 --init mae --condition hmm_k6810
```

## Citation

Please cite the paper and the archived version of this software:

> Ozawa, M. (2026). Ordered HMM Pretraining (Version 1.0.0) [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.25080171

`CITATION.cff` holds the citation data.

## License

The code is released under the [MIT License](LICENSE). The license does not cover the
seismic data, the interpretations or the images in `figures/`; see
[docs/data.md](docs/data.md) and [figures/README.md](figures/README.md).
