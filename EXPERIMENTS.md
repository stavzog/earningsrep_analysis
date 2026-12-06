# Experiment log

One row per experiment: what was run, the outcome and whether it is still
current. Add a row for every new run. Validation is 2023 (1,258 events) and
test is 2024–2025 (2,020 events, 50.1% UP). Detailed outputs for the current
models are in [`results/model_tuning/`](results/model_tuning/), and the
procedure is in [`HANDOFF.md`](HANDOFF.md) §7.
The full interpretation and limitations are in [`REPORT.md`](REPORT.md).

## Current results

Directional accuracy. A, B and C are the mean ± sample std over 5 seed models
(42–46), with the test set evaluated once after all three were frozen.

| Model | Inputs | Config (hidden / lr / wd) | Validation | Test |
|---|---|---|---|---|
| B0 random | — | seed 42 | 49.5% | 49.0% |
| B1 EPS rule | EPS surprise > 0 → UP | — | 58.8% | 57.0% |
| B2 tone-change rule | tone change > 0 → UP | — | 58.5% | 55.2% |
| B3 logistic regression | 16 current-call | C = 1 | 57.9% | 59.0% |
| A feedforward | 16 current-call | 16 / 0.001 / 0 | 59.6 ± 0.7% | 59.1 ± 0.6% |
| B feedforward | A + tone change (17) | 16 / 0.001 / 1e-4 | 61.4 ± 1.0% | 60.4 ± 0.5% |
| **C GRU** | last 4 calls (4 × 16) | 16 / 0.001 / 1e-4 | 60.9 ± 0.5% | **60.8 ± 0.8%** |

What the results show:
- **C ≈ B.** C is 0.35 points ahead, which is within one SE and well inside
  the test sampling noise (about ±1.1 points). The sequence shows no clear gain
  beyond the explicit tone-change input.
- **B > A by 1.3 points.** The gap is consistent across seeds but similar in
  size to the sampling noise, and no paired significance test was run.
- **EPS carries much of the signal.** Removing it lowers validation accuracy
  by 4.8 (A), 3.9 (B) and 2.5 (C) points.
- The class-level error analysis is in [`REPORT.md`](REPORT.md#error-analysis);
  per-seed confusion counts are in
  [`results/model_tuning/test_confusion_by_seed.csv`](results/model_tuning/test_confusion_by_seed.csv).
  They are derived from saved test metrics and do not rerun inference. To
  regenerate the CSV, run `python scripts/summarize_test_confusion.py`.

## Figures

- [Test accuracy for baselines and neural models](figures/test_accuracy_baselines_models.png)
- [Validation accuracy with and without EPS surprise](figures/validation_accuracy_eps_ablation.png)

The plotting scripts are alongside the figures in `figures/`. Run either from
the repository root:

```sh
python figures/plot_test_accuracy_baselines_models.py
python figures/plot_validation_accuracy_eps_ablation.py
```

They read the curated results in `results/model_tuning/`; they do not retrain or
evaluate models.

## Log

| # | Date | Experiment | Setup | Outcome | Status |
|---|---|---|---|---|---|
| 1 | 2026-12-01 | Baselines B0–B3 | Rules and L2 logistic regression; PR #31 | Table above | Current |
| 2 | 2026-12-01 | Feedforward A/B, first version | 8-point grid with dropout, batch 256, seeds 0–4, one config shared by A and B; PR #32 (closed) | Val 60.4 / 61.9%, **test 60.1 / 60.6%** | **Superseded.** Its test results were seen before the final protocol (disclosed in HANDOFF.md). |
| 3 | 2026-12-01 | GRU grid, first run | 12 configs, seed 42, picked by validation accuracy | 32 / 0.0003 / 1e-4, val 61.6% (one seed) | Superseded by #4–5; the selection rule changed to mean validation loss |
| 4 | 2026-12-01 | GRU grid (stage 1) | 12 configs, seed 42 | All between 59.9% and 61.6% val acc | Current |
| 5 | 2026-12-01 | GRU 5-seed rerun (stage 2) | Top 4 by loss + accuracy pick, seeds 42–46 | Winner 16 / 0.001 / 1e-4; all hidden-16 configs within one SE | Current |
| 6 | 2026-12-01 | GRU without EPS | Winner, 15 features, seeds 42–46 | Val 58.4% (vs 60.9%) | Current (diagnostic) |
| 7 | 2026-12-01 | A grid + 5-seed rerun | Same procedure as the GRU | Winner 16 / 0.001 / 0 | Current |
| 8 | 2026-12-01 | B grid + 5-seed rerun | Same procedure as the GRU | 32 / 0.001 / 1e-4 had the lowest loss; one-SE tie → 16 / 0.001 / 1e-4 | Current |
| 9 | 2026-12-01 | A and B without EPS | Winners, seeds 42–46 | Val A 54.8%, B 57.6% | Current (diagnostic) |
| 10 | 2026-12-01 | One-time test of A, B and C | 5 seed models each, frozen at pre-squash commit `2cc9ea8` (the code is identical to this PR's `train_models.py` and `evaluate_test.py`) | Table above | Current, final |

Notes:
- **Baseline numbers:** taken from PR #31. The PR #32 branch reported slightly
  different baseline numbers (for example, B3 test 58.8%); the cause hasn't
  been checked.
- **Reproducing:** commands are in [`REPRODUCING.md`](REPRODUCING.md). After a new
  run, `python scripts/export_results.py` refreshes `results/model_tuning/`.
