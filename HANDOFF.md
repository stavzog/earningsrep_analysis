# Project Handoff: Earnings Call Tone and Next-Day Market Performance

Context for the coding agent. This is a university ML class project. The current pitch deck is the source of truth for the revised project direction. Decisions that still need team agreement are marked **[OPEN]**; details to confirm from the data or tools are marked **[VERIFY]**. Do not silently turn open questions into assumptions.

---

## 1. Research question

**Can shifts in management's tone between earnings calls predict whether a stock beats the market on the next relevant trading day?**

Formal objective: use earnings-call language and tone features to predict whether the company's stock return is higher or lower than the market benchmark's return on the event trading day. Compare a current-call feedforward model, a feedforward model with an explicit tone-change input, and a GRU that reads a sequence of recent calls.

Expected outcome: direction is hard to predict because markets are efficient. A modest result is acceptable; the priority is a clean, fair comparison using the same examples and chronological splits (§7–8).

---

## 2. Data sources

| Data | Source | Notes |
|---|---|---|
| Earnings call transcripts | Hugging Face `kurry/sp500_earnings_transcripts` | 33,362 rows, 685 companies, 2005-10 to 2025-05, Parquet, ~1.8 GB, single `train` split |
| Daily stock prices | `yfinance` | Use adjusted prices (`auto_adjust=True`) so splits and dividends don't create fake returns |
| Market benchmark | `yfinance` ticker `RSP` (equal-weight S&P 500 ETF) | Compare the stock return with RSP's return |
| EPS actual vs. estimate | `yfinance` `Ticker.get_earnings_dates(limit=...)` → `EPS Estimate`, `Reported EPS`, `Surprise(%)` | `limit=100` reaches back to the early 2000s; 98.1% of eligible events match an EPS row (see [`DATA_INVENTORY.md`](DATA_INVENTORY.md#eps-coverage)) |
| Sentiment model | Hugging Face `ProsusAI/finbert` | Pre-trained and frozen; use chunk-level positive/negative/neutral probabilities |
| Keyword dictionary | Loughran–McDonald Master Dictionary (Notre Dame SRAF) | Positive / Negative / Uncertainty word lists; role in the model comparison is **[OPEN]** |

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

### 5.4 Loughran–McDonald dictionary

The pitch deck includes Loughran–McDonald word lists as a sentiment resource. **[OPEN]** Confirm its role and features in the planned model/baseline comparison before adding it to the pipeline.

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

**Feedforward models A and B (decided; issues #10, #14):** PyTorch ReLU MLPs with dropout and one logit output. A uses the 16 B3 inputs; B uses the same 16 plus `tone_change`. EPS is mapped to `[0, 1]` as in B3, then every input is standardized with train-split statistics. A and B share one configuration chosen from a small grid (hidden layers `(32,16)` or `(64,32)`, dropout 0.2 or 0.4, Adam learning rate `1e-3` or `3e-4`; weight decay `1e-4`, batch 256, at most 200 epochs) by the lowest 2023 validation BCE loss averaged over both models and five seeds (0–4). Each run stops early on validation loss (patience 20) and restores its best weights. Test results are read only after selection. Implemented in `scripts/run_feedforward.py`.

**[OPEN]** Choose GRU (model C) architecture details and a tuning/early-stopping procedure using the validation set. Do not tune against the test set.

### Ablations

Any additional ablations are **[OPEN]** and should be scoped after the core deck comparisons are working.

---

## 8. Evaluation

- Primary metric: **directional accuracy** on the 2024–2025 test set.
- Compare all models on the same held-out test examples.
- The deck's success criterion is to outperform the baseline models on unseen data. **[OPEN]** Define which comparisons constitute success and whether secondary metrics are required.
- Neural models report test accuracy as the mean ± population standard deviation over five training seeds (0–4). Results also list an "always UP" reference accuracy, which is not one of the agreed baselines.
- Report class balance and per-model test accuracy so results can be interpreted in context.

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

## 11. Suggested repo layout
```
data/raw/            # HF parquet, price CSVs (gitignored)
data/interim/        # sections.parquet, finbert_chunks.parquet, labels.parquet
data/processed/      # features.parquet, windows_{train,val,test}.npz
src/
  load_transcripts.py
  prices.py          # yfinance download + caching, ticker mapping
  labels.py          # event-day logic and stock-versus-RSP return labels
  sections.py        # prepared remarks / analyst Q / mgmt A split
  finbert_features.py
  lm_features.py
  windows.py
  models.py          # MLP, GRU
  train.py / evaluate.py
notebooks/           # EDA, sanity checks, figures
config.yaml          # thresholds, windows, dates, seeds
```
Set random seeds, cache every expensive step, and log the counts at each filter step.

---

## 12. Literature (for the comments and report)
- Price, Doran, Peterson & Bliss (2012). Earnings conference calls and stock returns: the incremental informativeness of textual tone. *Journal of Banking & Finance* 36. (Dictionary tone in the Q&A predicts returns, but each call is scored on its own)
- Loughran & McDonald (2011). When is a liability not a liability? *Journal of Finance*. (Finance-specific dictionary)
- Ebrahim (2019). LSTM on earnings calls, Stanford CS230. (About 50% accuracy, single calls, raw text)
- Matsumoto, Pronk & Roelofsen (2011), *The Accounting Review*. (The Q&A section is more informative)
- Cohen, Malloy & Nguyen (2020). Lazy Prices, *Journal of Finance*. (Changes in company text matter)
- Kogan et al. (2009); Qin & Yang (2019). (Text predicts volatility)
- Araci (2019). FinBERT.