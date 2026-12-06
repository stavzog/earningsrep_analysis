# Findings and limitations

Can changes in management's tone between earnings calls predict whether a
stock beats the equal-weight S&P 500 (RSP) on the event trading day? This
report summarizes the final model comparison (`HANDOFF.md` §7). Every number
comes from [`results/model_tuning/`](results/model_tuning/) and
[`EXPERIMENTS.md`](EXPERIMENTS.md). The procedure is in PR #33, and the
baselines are from PR #31.

## Setup in brief

- **Task:** predict UP/DOWN (stock return minus RSP return) on the event
  trading day.
- **Inputs:** 15 FinBERT sentiment features per call (five each for prepared
  remarks, analyst questions and management answers) plus capped EPS surprise.
- **Chronological split:**

  | Split | Years | Events |
  |---|---|---|
  | Train | 2015–2022 | |
  | Validation | 2023 | 1,258 |
  | Test | 2024–2025 | 2,020 (50.1% UP) |

- **Models:**

  | Model | Description |
  |---|---|
  | A | feedforward network, current call |
  | B | A plus one explicit tone-change input |
  | C | GRU over the last four calls |

- **Tuning:** A, B and C were tuned with the same procedure and code:
  - a 12-configuration grid
  - the top candidates rerun with 5 seeds (42–46)
  - the winner chosen by lowest mean validation loss, with ties within one SE
    going to the smaller model
- **Testing:** each frozen model was evaluated **once** on the test set. The
  reported score is the mean ± sample standard deviation of the 5 seed models'
  test accuracy.

## Results

Directional accuracy on the same events for every model:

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

The test accuracy has a binomial sampling noise of about ±1.1 points (one SE
at 60% accuracy with n = 2,020). On validation it is about ±1.4 points.

### Main finding: C ≈ B

- The GRU scored 60.8 ± 0.8% and B scored 60.4 ± 0.5%.
- The 0.35-point gap is smaller than either model's seed-to-seed spread, and
  well inside the test sampling noise.
- Matched by seed, C beat B for 3 of the 5 seeds.
- C has the lowest mean test loss (0.660 vs 0.665).

So **the sequence of the last four calls shows no clear gain beyond the single
explicit tone-change input.** `HANDOFF.md` §7 lists how to read this outcome:
"the explicit change may capture most of the useful signal". The data does not
show that the sequence is useless either. It shows that any extra signal is too
small to detect here.

### Supporting results

- **B vs A (+1.3 points):** B beat A for all 5 matched seeds, so the gap is
  consistent. It is still about the size of the sampling noise, and no paired
  test was run. This is weak evidence that the explicit tone-change input
  helps.
- **Neural models vs the baselines:** A, B and C all reach 59–61%.
  - That is about 9–11 points above the 50.1% always-UP rate, far beyond the
    noise.
  - Against B1 (EPS rule, 57.0%), the gap is 2–4 points.
  - Against B3 (logistic regression on the same 16 inputs, 59.0%), the gap is
    0.1–1.8 points. That is within or near the noise, so the neural models add
    little over a linear model.
- **EPS carries much of the signal.** Retraining each winner without the EPS
  input lowered validation accuracy:

  | Model | With EPS | Without EPS | Drop |
  |---|---|---|---|
  | A | 59.6% | 54.8% | 4.8 points |
  | B | 61.4% | 57.6% | 3.9 points |
  | C | 60.9% | 58.4% | 2.5 points |

  - Without EPS the ordering is C > B > A, so the tone inputs carry some
    signal of their own.
  - The C–B gap is within noise there too.
  - This is a validation diagnostic only; the test set was not used.
- **The models lean UP.** They predict UP for 58–61% of test events, while
  only 50.1% are UP.

### Success criterion

> **[OPEN]** `HANDOFF.md` §8 says the deck's goal is to "outperform the
> baseline models on unseen data", but the team has not agreed which
> comparison defines success. The answer depends on that choice:
>
> | If success means beating… | Result |
> |---|---|
> | chance or always-UP (50%) | Yes, clearly |
> | the EPS rule B1 (57.0%) | Yes, by 2–4 points (no paired test) |
> | the best baseline B3 (59.0%) | Not clearly: +0.1 to +1.8 points, within noise |
> | B, for the GRU (C > B) | No: C ≈ B |
>
> Fill this in once the team decides, and update `HANDOFF.md` §8.

## Disclosures

1. **The A/B test results were seen early.** An earlier A/B implementation
   (closed PR #32) was evaluated on the test set. It scored 60.1% / 60.6%, and
   the results were posted on #10 and #14 before the final protocol was fixed.
   A and B were then re-tuned on validation only, with the same code as the
   GRU. Even so, the team had already seen their test performance.
2. **The GRU's selection rule was written after its first grid.** The rule
   (lowest mean validation loss, one-SE ties to the smaller model) was set
   after the stage-1 single-seed grid had been run and seen. It was fixed
   before the multi-seed reruns, the ablation and the A/B tuning, but not
   before stage 1. The first run, picked by validation accuracy, would have
   chosen hidden 32 instead of hidden 16.
3. **The baseline numbers differ slightly between PRs.** PR #32 reported
   slightly different baseline numbers from PR #31 (for example, B3 test 58.8%
   vs 59.0%). This report cites PR #31. The cause hasn't been investigated.

## Limitations

- **The validation set is small and noisy.**
  - With 1,258 events, sampling noise is about ±1.4 points.
  - For every model, the hidden-16 configurations are within about one SE of
    each other in validation loss. The chosen learning rate and weight decay
    are therefore not meaningful, only the hidden size.
  - The seed standard deviation reflects only initialization noise, not
    sampling noise, so it understates the true uncertainty.
- **Survivorship bias.** Prices come from yfinance, which often lacks delisted
  companies (`HANDOFF.md` §4). The sample leans toward firms that survived,
  which may flatter any signal.
- **No significance test.**
  - The C-vs-B, B-vs-A and model-vs-baseline comparisons are judged against
    the seed spread and approximate binomial noise only.
  - A paired test on the same test events (for example, McNemar or a
    bootstrap) was not run.
  - Running one would not reuse the test set for selection, but it is out of
    scope here and should be a separate issue.
- **There is one test period.** 2024–2025 is a single market regime, and
  results may not hold in other years.
- **EPS dominates.** Much of the accuracy comes from the earnings surprise,
  which is not a language feature. The tone-specific signal is the smaller
  part of the result (see the ablation).

## Conclusion

Earnings-call sentiment plus EPS predicts next-day direction relative to RSP
at about 60% accuracy on 2024–2025, clearly above chance. Most of that comes
from EPS. The explicit tone-change input appears to help modestly (B > A, not
tested for significance). Reading the last four calls with a GRU adds nothing
detectable beyond that single input (C ≈ B). This fits the project's stated
expectation (`HANDOFF.md` §1) that direction is hard to predict and a modest
result is acceptable.
