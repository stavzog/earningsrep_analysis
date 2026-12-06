# Findings and limitations

Can changes in management's tone between earnings calls predict whether a
stock beats the equal-weight S&P 500 (RSP) on the event trading day? This
report summarizes the final model comparison (`HANDOFF.md` §7). Every number
comes from [`results/model_tuning/`](results/model_tuning/) and
[`EXPERIMENTS.md`](EXPERIMENTS.md). Reproduction steps are in
[`REPRODUCING.md`](REPRODUCING.md).

## Setup in brief

- **Task:** predict UP/DOWN based on the stock return relative to RSP on the
  event trading session.
- **Inputs:** 15 FinBERT sentiment features per call (five each for prepared
  remarks, analyst questions and management answers) plus capped EPS surprise.
- **Chronological split:**

  | Split | Years | Events |
  |---|---|---|
  | Train | 2015–2022 | 9,261 |
  | Validation | 2023 | 1,258 |
  | Test | 2024–2025 | 2,020 (50.1% UP) |

- **Models:**

  | Model | Description |
  |---|---|
  | A | Feedforward network, current call |
  | B | A plus one explicit tone-change input |
  | C | GRU over the last four calls |

- **Tuning:** A, B and C were tuned with the same procedure and code:
  - A 12-configuration grid.
  - Top candidates rerun with five seeds (42–46).
  - The winner selected by lowest mean validation loss, with ties within one
    standard error going to the smaller model.
- **Testing:** each frozen model was evaluated once on the test set. The
  reported score is the mean and sample standard deviation of the five seed
  models' test accuracy.

## Prior hypotheses

These hypotheses were formed at the beginning of the project, before any
results were observed:

1. We expected modest directional accuracy, in the low 50s, because
   market-relative return direction is difficult to predict.
2. We expected model B, with an explicit management-tone-change feature, to
   outperform model A, which uses current-call features only.
3. We expected model C, a GRU over the four most recent calls, to outperform
   model B, which already includes an explicit tone-change feature.

## Results

Directional accuracy on the same test events for every model:

| Model | Validation (2023) | Test (2024–2025) | Test predicted UP |
|---|---|---|---|
| Always UP (class balance) | | 50.1% | 100% |
| B0 random | 49.5% | 49.0% | |
| B1 EPS rule | 58.8% | 57.0% | |
| B2 tone-change rule | 58.5% | 55.2% | |
| B3 logistic regression | 57.9% | 59.0% | |
| A feedforward | 59.6 ± 0.7% | 59.1 ± 0.6% | 60.7% |
| B feedforward + tone change | 61.4 ± 1.0% | 60.4 ± 0.5% | 60.5% |
| **C GRU, last 4 calls** | 60.9 ± 0.5% | **60.8 ± 0.8%** | 57.9% |

The test accuracy has binomial sampling noise of about ±1.1 points (one
standard error at 60% accuracy with 2,020 events). On validation, it is about
±1.4 points.

### How the hypotheses fared

- **Expected low-50s accuracy:** the three neural models scored 59.1–60.8%,
  higher than expected. These results are still modest, not strong predictive
  performance.
- **B > A:** B scored 1.3 points higher than A and beat A for all five matched
  seeds. This is consistent with the hypothesis, but no paired significance
  test was run.
- **C > B:** C scored 0.35 points higher than B and beat it for three of five
  matched seeds. This is within the sampling noise and does not show a clear
  gain from the sequence. The hypothesis is not supported by these results.

### Main finding: C ≈ B

- The GRU scored 60.8 ± 0.8% and B scored 60.4 ± 0.5%.
- The 0.35-point gap is smaller than either model's seed-to-seed spread and
  well inside the test sampling noise.
- C has the lowest mean test loss (0.660 vs 0.665).

The sequence of the last four calls shows no clear gain beyond the single
explicit tone-change input. The results do not show that the sequence is
useless; any additional signal is too small to detect here.

### Supporting results

- **Neural models vs the baselines:** A, B and C scored 59–61%.
  - That is about 9–11 points above the 50.1% always-UP rate.
  - Against B1 (EPS rule, 57.0%), the gap is 2–4 points.
  - Against B3 (logistic regression on the same 16 inputs, 59.0%), the gap is
    0.1–1.8 points. The neural models add little over a linear model.
- **EPS carries much of the signal.** Removing EPS lowered validation accuracy:

  | Model | With EPS | Without EPS | Drop |
  |---|---|---|---|
  | A | 59.6% | 54.8% | 4.8 points |
  | B | 61.4% | 57.6% | 3.9 points |
  | C | 60.9% | 58.4% | 2.5 points |

  Without EPS, the ordering is C > B > A, so the tone inputs carry some signal
  of their own. The C–B gap is within noise there too. This is a validation
  diagnostic; the test set was not used.
- **The models lean UP.** They predict UP for 58–61% of test events, while
  only 50.1% are UP.

### Error analysis

For neural models A, B and C, the saved per-seed accuracy and predicted-UP
rates, together with the test-set class counts, allow the confusion counts to
be reconstructed without running the models again. The table shows the mean
counts and class recall across the five separately evaluated seed models; it is
not an ensemble.

| Model | TN | FP | FN | TP | DOWN recall | UP recall |
|---|---:|---:|---:|---:|---:|---:|
| A | 488.0 | 519.0 | 306.8 | 706.2 | 48.5% | 69.7% |
| B | 503.0 | 504.0 | 295.6 | 717.4 | 50.0% | 70.8% |
| C | 532.2 | 474.8 | 317.8 | 695.2 | 52.9% | 68.6% |

Here, TN means an actual DOWN predicted DOWN; FP, an actual DOWN predicted UP;
FN, an actual UP predicted DOWN; and TP, an actual UP predicted UP. All three
models have higher UP recall than DOWN recall, and make more false-UP
predictions than missed-UP predictions. Compared with B, C has higher DOWN
recall and fewer false-UP predictions, but lower UP recall and more missed-UP
predictions. This is a descriptive tradeoff, not evidence of a reliable
improvement.

The immediate explanation for the recall gap is that the models predict UP
more often than UP occurs: 58–61% of predictions are UP, versus 50.1% actual UP
events. At the fixed 0.5 decision threshold, this UP-leaning operating point
produces both higher UP recall and more false-UP errors. The always-UP baseline
illustrates the limitation: it has 100% UP recall but 0% DOWN recall. So higher
UP recall alone does not show that the models learned UP events better. These
aggregate metrics cannot tell why the model scores lean UP; we did not retain
event-level scores or analyze errors by features, so we cannot attribute the
pattern to EPS, tone or another specific input.

Per-seed counts are in
[`results/model_tuning/test_confusion_by_seed.csv`](results/model_tuning/test_confusion_by_seed.csv).
The CSV contains aggregate counts, not event-level predictions. The confusion
counts are derived from the saved test metrics; no additional inference or model
selection was performed.

### Success criterion

The team defined success as beating the EPS rule (B1, 57.0% test accuracy).
By that standard the project succeeded:

- A, B and C beat B1 by 2.1, 3.4 and 3.8 points.
- No paired significance test was run.

For context, the networks do not clearly beat logistic regression (B3, 59.0%).
The GRU does not clearly beat B.

## Disclosures

1. **The A/B test results were seen early.** An earlier A/B implementation
   (closed PR #32) was evaluated on the test set. It scored 60.1% / 60.6%, and
   the results were posted on issues #10 and #14 before the final protocol was
   fixed. A and B were then retuned on validation only, with the same code as
   the GRU. Even so, the team had already seen their earlier test performance.
2. **The GRU's selection rule was written after its first grid.** The rule
   (lowest mean validation loss, one-standard-error ties to the smaller model)
   was set after the stage-1 single-seed grid had been run and seen. It was
   fixed before the multi-seed reruns, the ablation and the A/B tuning, but not
   before stage 1. The first run, picked by validation accuracy, would have
   chosen hidden size 32 instead of 16.
3. **The baseline numbers differ slightly between PRs.** PR #32 reported
   slightly different baseline numbers from PR #31 (for example, B3 test
   accuracy 58.8% vs 59.0%). This report cites PR #31.

## Limitations

- **The validation set is small and noisy.**
  - With 1,258 events, sampling noise is about ±1.4 points.
  - For every model, the hidden-size-16 configurations are within about one
    standard error of each other in validation loss. The selected learning
    rate and weight decay are therefore not meaningful.
  - Seed standard deviation reflects initialization noise, not sampling noise,
    so it understates total uncertainty.
- **Survivorship bias.** Prices come from yfinance, which often lacks delisted
  companies (`HANDOFF.md` §4). The sample leans toward firms that survived,
  which may flatter any signal.
- **No significance test.**
  - The C-vs-B, B-vs-A and model-vs-baseline comparisons are judged against
    seed spread and approximate binomial noise only.
  - A paired test on the same test events (for example, McNemar's test or a
    bootstrap) was not run.
- **There is one test period.** 2024–2025 is a single market regime; results
  may not hold in other years.
- **EPS contributes much of the accuracy.** The tone-specific signal is the
  smaller part of the result.

## Conclusion

Earnings-call sentiment plus EPS predicted event-session direction relative to
RSP at about 60% accuracy on 2024–2025. This is above the EPS-rule baseline and
meets the agreed success criterion. Much of the accuracy comes from EPS. The
explicit tone-change input showed a modest advantage over the current-call
model, but it was not tested for significance. The GRU showed no clear gain
beyond that feature. The observed results were stronger than the prior low-50s
accuracy expectation, but did not support the hypothesis that the sequence
would outperform model B.
