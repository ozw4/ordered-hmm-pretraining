# Reproducing the experiments

Run the stages in this order for each survey `S` in `f3`, `parihaka` and `volve`. Later
stages read the output of earlier ones from `runs/`. Use `--run-root`, `--data-root` and
`--config-dir` for other locations.

## 1. Data

See [data.md](data.md).

## 2. Source encoders

```bash
ordered-hmm pretrain random --survey $S         # untrained weights
ordered-hmm pretrain mae --survey $S            # masked autoencoder, 100 epochs
ordered-hmm pretrain bt --survey $S             # local Barlow Twins, 3 epochs
ordered-hmm pretrain mae-continue --survey $S   # 25 more epochs, last encoder block
```

## 3. Pseudo-labels and pretraining on them

```bash
for I in random mae bt; do
  ordered-hmm embed --survey $S --init $I --condition source
  ordered-hmm targets hmm --survey $S --init $I
  ordered-hmm targets kmeans --survey $S --init $I
  for C in hmm_k6810 hmm_k6 kmeans; do
    ordered-hmm pretrain ordered --survey $S --init $I --condition $C
  done
done
```

| `--condition` | Meaning in the paper |
| --- | --- |
| `none` | without HMM pretraining |
| `hmm_k6810` | Ordered HMM, K = 6, 8, 10 |
| `hmm_k6` | Ordered HMM, K = 6 |
| `kmeans` | unordered k-means labels, K = 6, 8, 10 |

With `--init mae --condition none`, the evaluated encoder is the one from `mae-continue`,
which received as many additional epochs as the encoders with pseudo-labels. The random
and Barlow Twins encoders are evaluated as they are.

## 4. Downstream decoders

```bash
for I in random mae bt; do
  for C in none hmm_k6810 hmm_k6 kmeans; do
    ordered-hmm embed --survey $S --init $I --condition $C
    ordered-hmm decode --survey $S --init $I --condition $C
  done
done
```

`decode` covers the three label budgets and five layouts and skips finished fits. Select
single fits with `--size` and `--layout`. Each fit selects its epoch on the validation
sections and then scores the common test set once.

| Survey | Selection on validation | Primary test metric |
| --- | --- | --- |
| F3 | macro-F1 | mean IoU |
| Parihaka | channel IoU | channel IoU |
| Volve | mean absolute error | mean absolute error |

## 5. Tables and figures

```bash
ordered-hmm table 2
ordered-hmm table 3
ordered-hmm figure 2    # also 3, 4, 5 and 6
```

The tables average five layouts. Figures 2 to 6 use the large label budget of the first
layout. Figure 1 is a schematic and has no code.

## Seeds and repeatability

All encoders, pseudo-labels and prototype heads use seed 42, and all decoders use seed
42000. The numbers 0 to 4 that select F3 training tokens identify the layouts.

Training on a GPU is not bitwise repeatable for the encoders, so encoders trained from
scratch can differ slightly from those of the paper. Embeddings also depend slightly on
the software version, which can move single pseudo-labels near state boundaries. Decoder
fits from identical embeddings use deterministic kernels.

## Computing time

The experiments ran on one NVIDIA H100, partly shared with other jobs. As a rough guide,
one survey needs about four hours for the masked autoencoder and one to two hours for
each of the other encoder runs. A decoder fit takes from a few minutes to about an hour.
All surveys together have 540 fits.

An interrupted `pretrain` command continues after its last complete epoch when it is
started again. `--max-steps` stops a trial run early; delete its checkpoint before the
full run.
