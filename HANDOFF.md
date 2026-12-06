# Project Handoff: Earnings-call Tone and Relative Stock Returns

This handoff records the agreed study design and implemented modeling protocol
for this university project. See [`README.md`](README.md) for an overview,
[`REPRODUCING.md`](REPRODUCING.md) for commands,
[`DATA_INVENTORY.md`](DATA_INVENTORY.md) for the data snapshot, and
[`EXPERIMENTS.md`](EXPERIMENTS.md) for results and experiment history.

---

## 1. Research question

**Can shifts in management's tone between earnings calls predict whether a stock beats the market on the event session assigned to the call?**

Formal objective: use earnings-call language and tone features to predict whether the company's stock return is higher or lower than the market benchmark's return on the event trading day. Compare a current-call feedforward model, a feedforward model with an explicit tone-change input, and a GRU that reads a sequence of recent calls.

### Prior hypotheses

These hypotheses were formed at the beginning of the project, before any
results were observed:

1. We expected modest directional accuracy, in the low 50s, because
   market-relative return direction is difficult to predict.
2. We expected the feedforward model with an explicit change in management's
   tone between consecutive calls (B) to outperform the current-call model (A).
3. We expected the GRU over the four most recent calls (C) to outperform B,
   which already includes an explicit tone-change input.

The target is market-relative direction on the event session, not the stock's
absolute next-day direction. Results and how they compare with these hypotheses
are in [`REPORT.md`](REPORT.md).

---

## 2. Data sources

| Data | Source | Notes |
|---|---|---|
| Earnings call transcripts | Hugging Face `kurry/sp500_earnings_transcripts` | 33,362 rows, 685 companies, 2005-10 to 2025-05, Parquet, ~1.8 GB, single `train` split |
| Daily stock prices | `yfinance` | Use adjusted prices (`auto_adjust=True`) so splits and dividends don't create fake returns |
| Market benchmark | `yfinance` ticker `RSP` (equal-weight S&P 500 ETF) | Compare the stock return with RSP's return |
| EPS actual vs. estimate | `yfinance` `Ticker.get_earnings_dates(limit=...)` → `EPS Estimate`, `Reported EPS`, `Surprise(%)` | `limit=100` reaches back to the early 2000s; 98.1% of eligible events match an EPS row (see [`DATA_INVENTORY.md`](DATA_INVENTORY.md#eps-coverage)) |
| Sentiment model | Hugging Face `ProsusAI/finbert` | Pre-trained and frozen; use chunk-level positive/negative/neutral probabilities |

### Transcript dataset schema
```
symbol             str    ticker, e.g. "AAPL"
company_name       str
company_id         float  Capital IQ id
year               int    fiscal year
quarter            int    fiscal quarter 1–4
date               str    "YYYY-MM-DD HH:MM:SS"  (call date AND time)
content            str    full raw transcript
structured_content list[{speaker, text}]   speaker-by-speaker segments
```
```python
from datasets import load_dataset
ds = load_dataset("kurry/sp500_earnings_transcripts")["train"]
```

**Study window:** event calls from **2015 to 2025**, subject to data availability and the agreed chronological split below. Earlier calls may be needed to construct each company's call history.

---

## 3. Target / label

Compare the company's adjusted close-to-close return with the equal-weight S&P
500 benchmark (`RSP`) over the same event interval:

```text
stock return = stock adjusted close on event day
               / stock adjusted close on previous trading day - 1
relative return = stock return - RSP return
```

Label the event `UP` when the relative return is zero or positive and `DOWN`
when it is negative. A tie counts as `UP`.

### 3.1 Event trading day and call timing

Treat transcript timestamps as Eastern Time. Use the actual XNYS exchange
calendar, including holidays and early closes:

- A call before the session open maps to that same session.
- A call at or after the session open and before the actual session close is
  excluded.
- A call at or after the actual session close maps to the next session.
- A call on a weekend or market holiday maps to the next session.

This means a call exactly at 09:30 ET is excluded on a regular trading day, and
a call exactly at the session close maps to the next session.

Some transcript timestamps are not real call times: calls stamped between
21:00 and 05:59 ET, or on a weekend or market holiday (often a publication
date). For these, use the nearest yfinance earnings release time for the same
ticker within 7 days, then apply the rules above. If no release time is found,
exclude the event as `suspicious_call_timestamp`.

### 3.2 Binary target

- `UP` if the relative return is zero or positive; `DOWN` if it is negative.
- Use adjusted stock and RSP close prices for the event session and immediately
  preceding exchange session.
- Keep both prices, both returns, and their difference in the label audit data.

---

## 4. Preprocessing

1. Remove empty or very short transcripts (some `content` values have length 0). Remove duplicates on (symbol, date).
2. Ticker cleanup for yfinance: e.g. `BRK.B → BRK-B`, `BF.B → BF-B`, renamed tickers (`FB → META`, etc.). Record which tickers fail to download. Survivorship bias is a **known limitation**, since delisted companies are often missing from yfinance.
   Snapshot-specific findings and exclusions are recorded in [`DATA_INVENTORY.md`](DATA_INVENTORY.md).
3. **Split each call into 3 sections** using `structured_content`:
   - **Prepared remarks:** management segments before the Q&A starts
   - **Analyst questions:** analyst segments during the Q&A
   - **Management answers:** management segments during the Q&A
   - Drop operator segments (the operator usually announces the start of the Q&A, which is a good split marker)
   - Implemented in `scripts/split_transcript_sections.py` (all transcripts):
     - Participant lists (speakers `Executives`, `Company Representatives`, `Analysts`) and `TRANSCRIPT SPONSOR` / `Presentation` segments are not speech; the lists are used to identify roles.
     - The Q&A starts at the first operator segment after management has spoken that matches a Q&A phrase (e.g. "question-and-answer", "[Operator Instructions]", "first question", "question comes from"). Calls without an operator start the Q&A at the first `Q -`/`A -` speaker.
     - Q&A roles, in order: `Unidentified Analyst` or `Q -` → analyst; `Unidentified Company Representative`, `A -`, a prepared-remarks speaker, or a name in the management list → management; a name in the analyst list or introduced by the operator → analyst; anyone else → management (counted as unknown). Firm suffixes such as "Jane Doe - Acme" are ignored when matching names.
     - Calls with no detected Q&A keep the whole call as prepared remarks with empty Q&A sections, and record `split_note = no_qa_found`.
     - The `[Operator Instructions]` placeholder is removed from section text.

---

## 5. Features (input to the models)

### 5.1 FinBERT sentiment features

- Split each earnings call into prepared remarks, analyst questions, and management answers (§4).
- Split section text into sentence-preserving chunks of **about 128 tokens**, as described in the pitch deck.
- Run frozen `ProsusAI/finbert` on each chunk to obtain positive, negative, and neutral probabilities.
- The deck specifies **five sentiment values per section**, or 15 sentiment inputs per call, plus EPS as the 16th input. The five values are: mean positive, mean negative and mean neutral probability across chunks; the standard deviation of chunk net tone (positive − negative, population std, 0 for a single chunk); and the share of chunks whose top label is negative. An empty section gets 0 for all five.
- FinBERT's label order is `{0: positive, 1: negative, 2: neutral}` (`model.config.id2label`, checked by the script on every run).
- Scored calls: every eligible event plus up to 4 previous calls for the same ticker, which the GRU needs (§5.3).
- Per-chunk results are cached in `data/interim/finbert_chunks/` (`scripts/finbert_features.py`).

### 5.2 Earnings surprise and call-to-call change

- Include EPS as the 16th current-call input, as specified in the deck. The source is yfinance earnings history (`EPS Estimate`, `Reported EPS`, `Surprise(%)`).
- Use yfinance `Surprise(%)`, capped at ±100%. When EPS is missing, set the surprise to 0 (met expectations) and record that it was filled.
- The project tests whether a change in tone adds information. The deck's FFN-B adds one input for the change in management tone versus the previous call: the average of the prepared-remarks and management-answers net-tone changes (net tone = mean positive − mean negative). Events without a previous call get 0.

### 5.3 Sequence construction

- Each call is represented by the same 16 inputs.
- The GRU uses the company's last four calls in chronological order: an input of shape `(4, 16)`.
- Events with fewer than three previous calls are kept for every model. Their GRU windows are zero-padded at the oldest steps, with a mask marking real calls. Previous calls can be any earlier transcript for the ticker, eligible or not, ordered by corrected call time. EPS is matched to them with the same rule as for events.
- Any learned preprocessing, such as scaling, must be fitted on training data only.

---

## 6. Train / validation / test split (by date, never random)

| Split | Event dates |
|---|---|
| Train | 2015 – 2022 |
| Validation | 2023 (model selection and tuning) |
| Test | 2024 – 2025 (final evaluation; do not use for model selection) |

These calendar ranges come from the current pitch deck and replace the earlier split in this handoff. Split by event date, never randomly. No feature or sequence may use information from after its event date. Fit learned preprocessing using training data only.

---

## 7. Models: this ladder is the experiment

The reviewer's key point: to claim the GRU's gain comes from **sequential** information, the GRU has to beat a non-sequential model that already gets explicit change features.

| # | Model | Input |
|---|---|---|
| B0 | Random prediction | Expected accuracy: 50% |
| B1 | EPS rule | Beat → UP; miss → DOWN |
| B2 | Tone-change rule | Tone rose vs. the previous call → UP |
| B3 | Logistic regression | Same 16 current-call inputs |
| **A** | Feedforward network | Current call (16 inputs) |
| **B** | Feedforward network | A plus one explicit management-tone-change input (17 inputs) |
| **C** | **GRU** | Last four calls in order (4 × 16 inputs) |

### Baseline rules and logistic-regression configuration

- **B0:** generate 50/50 UP/DOWN predictions with fixed seed `42`. Assign draws
  in sorted `event_id` order so the same events receive the same predictions
  even if input rows are reordered.
- **B1:** positive capped `eps_surprise_feature` predicts `UP`; zero or negative
  predicts `DOWN`. Missing surprises are already filled with zero, so they also
  predict `DOWN`. Keep those events in the shared evaluation set.
- **B2:** positive `tone_change` predicts `UP`; zero or negative predicts
  `DOWN`. An event without a previous call has `tone_change = 0` and predicts
  `DOWN`.
- **B3:** use the same 16 current-call inputs as model A. Map capped EPS
  surprise from `[-100, 100]` to `[0, 1]` with
  `(surprise + 100) / 200`; this fixed mapping does not use validation or test
  statistics. Use L2 logistic regression with `C = 1` and a `0.5` probability
  threshold. Fit model parameters on training data only.
- All four baselines use the same eligible event rows and chronological splits.
  Report directional accuracy and class balance; do not select settings using
  test results.

How to read the results:
- B > A → the explicit tone-change input helps
- **C > B → the sequence carries information beyond the single explicit tone-change input.**
- C ≈ B → the explicit change may capture most of the useful signal; report this honestly.

Keep comparisons fair: use the same eligible events and splits, and document model configurations and tuning choices.

### GRU (C) architecture, tuning and selection rule

Recorded before the multi-seed runs. Validation (2023) only; the 2024–2025
test split is not loaded during tuning. Caveat: this rule was written after
the stage-1 single-seed grid had already been run and seen (an earlier
version of the procedure selected by single-seed validation accuracy), so it
was fixed in advance of the multi-seed runs and the ablation, not of stage 1.

- **Architecture:** one-layer, unidirectional GRU over the 4 × 16 window,
  oldest call first. Padded steps are masked (the hidden state is carried over
  unchanged), and a linear layer on the last hidden state gives one logit.
- **Training:** Adam, `BCEWithLogitsLoss`, batch size 32, at most 100 epochs,
  early stopping on validation loss with patience 10; the weights from the
  best validation-loss epoch are kept. Features are standardized with means
  and standard deviations from real (unpadded) training calls only.
- **Grid (12 configurations):** hidden size 8, 16, 32 × learning rate 0.001,
  0.0003 × weight decay 0, 0.0001.
- **Stage 1 (screening):** run the full grid with seed 42 and rank
  configurations by validation loss.
- **Stage 2 (multi-seed):** rerun the 4 configurations with the lowest stage-1
  validation loss with seeds 42, 43, 44, 45 and 46. Also rerun hidden 32 /
  learning rate 0.0003 / weight decay 0.0001, which an earlier single-seed run
  picked by validation accuracy, if it is not already among the 4.
- **Selection rule:** choose the configuration with the lowest **mean
  validation loss** across the 5 seeds. Validation accuracy is reported
  alongside but is not used to choose. One standard error is the sample
  standard deviation (n − 1) of the best configuration's 5 validation losses
  divided by √5. Every configuration whose mean validation loss is within one
  standard error of the best mean counts as tied, and ties go to the smallest
  hidden size; if that still leaves a tie, the lower mean validation loss wins.
- **Checkpoints:** every seed's run of the selected configuration is saved
  (`winner_seeds/seed_<seed>.pt`) with its full configuration, scaler,
  feature list and data provenance; `best_model.pt` is the seed-42 run.
- **Final test evaluation (agreed):** run once, only after A, B and C are all
  frozen. For each model, evaluate each of its 5 seed models on 2024–2025 and
  report the mean and standard deviation of test accuracy across seeds (not
  an ensemble of the five). Nothing is retuned after the test run.
- **Fairness:** the feedforward models A and B must later be tuned the same
  way: a 12-configuration grid, the same seeds (42 for screening, 42–46 for
  the multi-seed stage) and the same selection rule.
- **Diagnostic, not used for selection:** retrain the selected configuration
  without `eps_surprise_feature` (15 features per call) with the same 5 seeds
  and report its validation loss and accuracy next to the full model.

### Feedforward (A, B) architecture and tuning

Recorded before any feedforward training. Validation (2023) only; test
(2024–2025) rows are filtered out of `model_inputs.parquet` when it is read and
are never used. Everything not listed here is identical to the GRU rule above.

- **Inputs:** A = the same 16 current-call features the GRU sees for its latest
  call (`X[:, -1, :]`). B = A plus `tone_change` (17 inputs). Rows are aligned
  to the `event_id` order of `windows_train.npz` and `windows_validation.npz`,
  so A, B, C and B0–B3 use exactly the same events in each split; a missing,
  duplicated or extra event, or a feature/label mismatch with the windows, is
  an error.
- **Architecture:** one hidden layer with ReLU, then a linear layer giving one
  logit. No dropout, like the GRU.
- **Training, identical to the GRU:** Adam, `BCEWithLogitsLoss`, batch size 32,
  at most 100 epochs, early stopping on validation loss with patience 10,
  keeping the best-epoch weights. Each input is standardized with the mean and
  standard deviation of the training rows only.
- **Grid (12 configurations):** hidden width 8, 16, 32 × learning rate 0.001,
  0.0003 × weight decay 0, 0.0001.
- **Stage 1:** all 12 configurations with seed 42.
- **Stage 2:** the 4 configurations with the lowest stage-1 validation loss,
  plus the stage-1 validation-accuracy winner if it is not among them (the GRU
  also had this extra candidate), each with seeds 42–46. An accuracy tie in
  stage 1 goes to the lower validation loss.
- **Selection rule (same as the GRU):** lowest mean validation loss across the
  5 seeds. Configurations within one standard error of the best (the best
  configuration's sample standard deviation divided by √5) count as tied; ties
  go to the smallest hidden width, then the lower mean validation loss.
  Accuracy is reported but never used to choose.
- **Diagnostic, not used for selection:** retrain each winner without
  `eps_surprise_feature` with seeds 42–46.
- **B3** (logistic regression) stays exactly as specified above; it is not
  retuned.
- A, B and C are all implemented in `scripts/train_models.py` (one training
  loop, scaler, selection rule and set of outputs). The one-time test
  evaluation is in `scripts/evaluate_test.py`.
- **Disclosure: A/B test results were seen before this protocol.** An earlier
  A/B implementation (closed PR #32: an 8-point grid with dropout, seeds 0–4,
  one configuration shared by A and B) was evaluated on 2024–2025. Its test
  accuracy was posted on issues #10 and #14 before the shared procedure and
  the one-time test rule were fixed. That version is superseded: A and B
  were re-tuned on validation only with the procedure above. The team had
  still seen their earlier test numbers, and the write-up must say so.

### Ablations

The completed study includes the specified diagnostic that removes the EPS
surprise feature. No other ablations are part of the reported comparison.

---

## 8. Evaluation

- Primary metric: **directional accuracy** on the 2024–2025 test set.
- Compare all models on the same held-out test examples.
- Report class balance and test accuracy. For neural models, report the mean
  and sample standard deviation across the five seed models; do not combine
  their predictions into an ensemble.
- Freeze all models before evaluating the test set, and do not use test results
  for model selection or tuning. The test evaluation was run once.
- **Success criterion:** A, B and C beat the EPS rule (B1) on test accuracy.
  This project meets that criterion: A, B and C score 59.1%, 60.4% and 60.8%,
  compared with 57.0% for B1. These differences do not establish statistical
  significance; no paired test was run.
- Interpret model differences against the baselines and class balance without
  treating a small accuracy gap as proof of a reliable improvement. The results
  are in `EXPERIMENTS.md`; the full findings and limitations are in
  [`REPORT.md`](REPORT.md).

---

## 9. Project sanity checks

1. **Feature check:** inspect chunk scores and section aggregates on a small sample to catch parsing, tokenization, and label-order mistakes.
2. **Label check:** inspect event dates and stock-minus-RSP return differences for a hand-checked sample; report UP/DOWN balance and the number of examples lost at each filtering step.
3. **Comparison check:** confirm all baseline and neural models use the same event dates and chronological split.

---

## 10. Reviewer feedback this design addresses (keep these traceable)

1. The prediction target comes from the stock's return relative to RSP; FinBERT supplies text features, not labels.
2. Inputs are per-section FinBERT sentiment summaries plus EPS (§5.1).
3. The model comparison tests current-call inputs, an explicit management-tone-change input, and a four-call GRU sequence (§7).

---

## 11. Repository guide

- `scripts/` contains the data download, event-label, transcript-section,
  feature, dataset-building, training, evaluation, and results-export scripts.
- `tests/` contains the unit tests. Run them with the command in
  `REPRODUCING.md`.
- Local data and intermediate run outputs are kept in Git-ignored `data/` and
  `outputs/` directories. Curated experiment artifacts are in `results/`.
- `README.md` gives the project overview. `REPRODUCING.md` documents the
  pipeline and commands. `DATA_INVENTORY.md` describes the current data
  snapshot. `EXPERIMENTS.md` records results and past runs; `REPORT.md`
  interprets the findings and limitations.

---

## 12. Literature (for the comments and report)
- Price, Doran, Peterson & Bliss (2012). Earnings conference calls and stock returns: the incremental informativeness of textual tone. *Journal of Banking & Finance* 36.
- Ebrahim (2019). LSTM on earnings calls, Stanford CS230. (About 50% accuracy, single calls, raw text)
- Matsumoto, Pronk & Roelofsen (2011), *The Accounting Review*. (The Q&A section is more informative)
- Cohen, Malloy & Nguyen (2020). Lazy Prices, *Journal of Finance*. (Changes in company text matter)
- Kogan et al. (2009); Qin & Yang (2019). (Text predicts volatility)
- Araci (2019). FinBERT.