# Results

Model results for the comparison ladder in [`HANDOFF.md`](HANDOFF.md) §7.
Numbers here are summaries only; predictions and per-run outputs stay in the
Git-ignored `data/processed/` directory. Model C (GRU, #11) is not run yet.

## Data and split

All models use the same 12,539 eligible events from
`data/processed/model_inputs.parquet` (built by
`scripts/build_model_datasets.py` at commit `fd7b4c3`).

| Split | Event dates | Events | UP | DOWN |
|---|---|---|---|---|
| Train | 2015–2022 | 9,261 | 4,699 (50.7%) | 4,562 |
| Validation | 2023 | 1,258 | 645 (51.3%) | 613 |
| Test | 2024–2025 | 2,020 | 1,013 (50.1%) | 1,007 |

## Summary: directional accuracy

A and B are the mean ± population std over five training seeds (0–4). The
baselines are deterministic (B0 uses seed 42).

| Model | Inputs | Validation | **Test** |
|---|---|---|---|
| B0 random | — | 0.5032 | 0.4762 |
| B1 EPS rule | EPS surprise > 0 → UP | 0.5890 | 0.5698 |
| B2 tone-change rule | `tone_change` > 0 → UP | 0.5851 | 0.5515 |
| B3 logistic regression | 16 current-call | 0.5779 | 0.5876 |
| Always UP (reference, not an agreed baseline) | — | 0.5127 | 0.5015 |
| **A** feedforward | 16 current-call | 0.6037 ± 0.0063 | **0.6010 ± 0.0029** |
| **B** feedforward | 16 + `tone_change` | 0.6191 ± 0.0037 | **0.6063 ± 0.0047** |
| C GRU | 4 × 16 | not run | not run |

### Reading the results

- **A vs B3 (+1.3 points):** a small feedforward network does a little better
  than logistic regression on the same 16 inputs. Note that A and B standardize
  inputs while B3 uses them as specified in §7, so the gap also includes that
  preprocessing difference.
- **B vs A (+0.5 points):** B is ahead on test in 4 of 5 seeds (per-seed gaps
  −0.3, +1.3, +0.1, +1.1, +0.4 points). The gap is about the size of the
  seed-to-seed spread, so this is weak evidence that the explicit tone-change
  input adds information. On validation the gap is larger (+1.5 points).
- **EPS carries most of the signal:** the EPS rule alone reaches 57.0% on test.
  The event day includes the market's reaction to the earnings release, so this
  is expected.
- **Not overfit:** train, validation, and test accuracy are within about
  1–2 points for A and B.
- No success criterion has been agreed yet (`HANDOFF.md` §8 **[OPEN]**), so
  these results are reported without a pass/fail judgment.

## Models A and B (#10, #14)

### Configuration

- PyTorch MLP: `Linear → ReLU → Dropout` per hidden layer, one logit output,
  `BCEWithLogitsLoss`, Adam, threshold 0.5.
- Inputs: EPS surprise mapped to `[0, 1]` as in B3, then every input
  standardized with train-split mean and std.
- One configuration shared by A and B, chosen from an 8-point grid by the lowest
  2023 validation loss averaged over both models and all five seeds. Each run
  stops early on validation loss (patience 20) and restores its best weights.
  Test results were read only after selection.
- Fixed settings: weight decay `1e-4`, batch size 256, at most 200 epochs.
- CPU, deterministic PyTorch algorithms, one thread.

### Grid search (validation only)

| Config | Hidden | Dropout | LR | Mean val. loss | Mean val. acc. |
|---|---|---|---|---|---|
| **h32x16_d0.2_lr0.001 (selected)** | 32, 16 | 0.2 | 1e-3 | **0.6579** | 0.6114 |
| h64x32_d0.2_lr0.001 | 64, 32 | 0.2 | 1e-3 | 0.6585 | 0.6097 |
| h64x32_d0.4_lr0.001 | 64, 32 | 0.4 | 1e-3 | 0.6588 | 0.6109 |
| h64x32_d0.2_lr0.0003 | 64, 32 | 0.2 | 3e-4 | 0.6591 | 0.6110 |
| h32x16_d0.4_lr0.001 | 32, 16 | 0.4 | 1e-3 | 0.6593 | 0.6076 |
| h32x16_d0.2_lr0.0003 | 32, 16 | 0.2 | 3e-4 | 0.6600 | 0.6097 |
| h64x32_d0.4_lr0.0003 | 64, 32 | 0.4 | 3e-4 | 0.6605 | 0.6081 |
| h32x16_d0.4_lr0.0003 | 32, 16 | 0.4 | 3e-4 | 0.6634 | 0.6036 |

Configs differ by less than 0.006 in validation loss. Some `3e-4` runs were
still improving at epoch 200; none of the `1e-3` runs reached the epoch limit.

### Per-seed test results (selected config)

| Seed | A best epoch | A test acc. | B best epoch | B test acc. |
|---|---|---|---|---|
| 0 | 95 | 0.6025 | 125 | 0.5995 |
| 1 | 104 | 0.5975 | 130 | 0.6109 |
| 2 | 79 | 0.6015 | 79 | 0.6020 |
| 3 | 108 | 0.5980 | 134 | 0.6094 |
| 4 | 82 | 0.6054 | 76 | 0.6099 |

Test predictions lean slightly UP: A predicts UP for 57–60% of test events and
B for 54–63%, against 50.1% actual UP.

## Baselines B0–B3 (#12, #13, #15, #16)

Rerun on the same inputs with `scripts/run_baselines.py`; configuration as in
`HANDOFF.md` §7.

| Model | Train | Validation | Test | Test predicted UP |
|---|---|---|---|---|
| B0 | 0.4996 | 0.5032 | 0.4762 | 1,025 |
| B1 | 0.5710 | 0.5890 | 0.5698 | 1,590 |
| B2 | 0.5551 | 0.5851 | 0.5515 | 1,041 |
| B3 | 0.5862 | 0.5779 | 0.5876 | 1,270 |

B1 predicts UP for 79% of test events because most companies report EPS above
the analyst estimate. Events with missing EPS have a surprise of 0 and are
predicted DOWN.

## Reproduce

```sh
python -m pip install torch scikit-learn pandas pyarrow
python scripts/run_baselines.py
python scripts/run_feedforward.py        # about 2 minutes on a laptop CPU
python -m unittest discover -s tests -v
```

Versions used: Python 3.9.6, torch 2.8.0, numpy 2.0.2, pandas 2.3.3,
scikit-learn 1.6.1. Outputs (`baseline_*`, `feedforward_*`) are written to
`data/processed/`.
