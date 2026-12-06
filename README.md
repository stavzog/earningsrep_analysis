# Earnings-call tone and relative stock returns

This university research project asks whether changes in management's tone
across earnings calls help predict whether a company's stock outperforms the
equal-weight S&P 500 ETF (RSP). The target is the stock's return relative to
RSP on the trading session assigned to the call, not the stock's absolute
next-day direction.

## Prior hypotheses

These hypotheses were formed at the beginning of the project, before any
results were observed:

1. We expected modest directional accuracy, in the low 50s, because
   market-relative return direction is difficult to predict.
2. We expected the feedforward model with an explicit management-tone-change
   feature (B) to outperform the current-call-only model (A).
3. We expected the GRU using the four most recent calls (C) to outperform B,
   which already includes an explicit tone-change feature.

## Study design

The study uses FinBERT sentiment summaries for prepared remarks, analyst
questions and management answers, plus earnings-per-share surprise. It compares
four baselines with three neural models:

- **A:** feedforward network using the current call.
- **B:** feedforward network using the current call plus an explicit
  management-tone-change feature.
- **C:** GRU using the four most recent calls.

All models use chronological splits: train on 2015–2022, validate on 2023, and
test on 2024–2025. The primary metric is directional accuracy. The agreed
success criterion is for A, B and C to beat the EPS-rule baseline (B1).

## Main findings

On the held-out test set, A scored 59.1 ± 0.6%, B scored 60.4 ± 0.5%, and C
scored 60.8 ± 0.8%. All three beat B1 at 57.0%, meeting the success criterion.

B was 1.3 points above A, which is consistent with the tone-change hypothesis
but was not tested with a paired significance test. C was only 0.35 points
above B, within the sampling noise; the sequence did not show a clear gain over
the explicit tone-change feature. The observed accuracy was higher than the
low-50s expectation.

An earlier version of models A and B had test results seen before the final
protocol was set. This and other limitations are disclosed in the report.

## Project documents

- [`REPORT.md`](REPORT.md): findings, hypothesis outcomes, and limitations.
- [`HANDOFF.md`](HANDOFF.md): study protocol and modeling decisions.
- [`EXPERIMENTS.md`](EXPERIMENTS.md): experiment log and result tables.
- [`DATA_INVENTORY.md`](DATA_INVENTORY.md): data snapshot and coverage.
- [`REPRODUCING.md`](REPRODUCING.md): setup and commands to rerun the pipeline.
- `figures/`: assignment figures, including copied loss curves and accuracy
  charts. The loss-curve originals remain under `results/model_tuning/`.
