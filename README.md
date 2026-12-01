# Sentiment Analysis on Earnings Calls

We will be making a ANN model to predict whether a company's stock will go up or down based on earnings call data. Our main model will be a GRU that accepts 4-6 calls as input in order to learn the patterns in how tone changes. Then it predicts whether the stock price will increase or decrease.

## Download raw data

Install the loader dependencies and run the script from the project root:

```sh
python -m pip install datasets pandas yfinance pyarrow
python scripts/download_raw_data.py
```

The script saves transcripts and adjusted prices under the Git-ignored
`data/raw/` directory. It requests prices from 2013-12-01 up to (but not
including) 2025-06-01 and includes `RSP`; change the date constants in the
script if needed. It does not clean or label the data.

## Prepare labels and EPS features

Run from the project root after downloading the raw data:

```sh
python -m pip install exchange-calendars yfinance lxml
python scripts/download_eps.py
python scripts/prepare_event_labels.py
python scripts/validate_event_labels.py
python scripts/match_eps_to_events.py
```

- `download_eps.py` saves yfinance earnings history for every transcript
  ticker to `data/raw/eps/`. It runs first because the label script uses Yahoo
  earnings times to correct implausible transcript timestamps.
- `prepare_event_labels.py` writes a complete audit to
  `data/interim/event_labels_audit.parquet` and eligible labels to
  `data/processed/eligible_event_labels.parquet`.
- `validate_event_labels.py` checks calendar alignment, return calculations,
  labels, and representative samples.
- `match_eps_to_events.py` matches each eligible event to an EPS row and
  writes the capped surprise feature to `data/interim/event_eps.parquet`.

All outputs are Git-ignored.

## Split transcripts into sections

```sh
python scripts/split_transcript_sections.py
```

Writes prepared remarks, analyst questions, and management answers for every
transcript to the Git-ignored `data/interim/transcript_sections.parquet`, and
prints summary counts plus 20 sample calls for hand-checking.

## FinBERT sentiment features

```sh
python -m pip install torch transformers
python scripts/finbert_features.py
```

Scores every eligible event's call plus its 4 previous calls with
`ProsusAI/finbert` (uses the Apple GPU if available). Chunk scores are cached in
`data/interim/finbert_chunks/`, so an interrupted run resumes where it stopped.
Writes 15 features per call to `data/interim/finbert_features.parquet`. The full
run took about 6 hours on an Apple M3 (plugged in, Low Power Mode off).
Add `--max-calls 50` for a quick test.

## Build model datasets

```sh
python scripts/build_model_datasets.py
```

Joins labels, EPS surprise and FinBERT features into
`data/processed/model_inputs.parquet` (current-call inputs plus tone change)
and `data/processed/windows_{train,validation,test}.npz` (4-call GRU windows
with a mask). Run after `finbert_features.py`. No scaling is applied; fit any
scaling on the training split only.

## Run the baseline models

Install the logistic-regression dependency and run from the project root:

```sh
python -m pip install scikit-learn
python scripts/run_baselines.py
python -m unittest discover -s tests -v
```

Runs B0–B3 on the same chronological event splits. B3 maps the capped EPS
surprise from `[-100, 100]` to `[0, 1]`; it fits logistic regression on the
training split only. Predictions, metrics and the run configuration are written
under the Git-ignored `data/processed/` directory. Predictions use `1` for UP
and `0` for DOWN.

## Run the feedforward models (A and B)

```sh
python -m pip install torch scikit-learn pandas pyarrow
python scripts/run_feedforward.py
python -m unittest discover -s tests -v
```

Trains model A (16 current-call inputs) and model B (the same 16 plus
`tone_change`) with PyTorch on CPU. A and B share one configuration, picked
from an 8-point grid by the lowest 2023 validation loss averaged over both
models and seeds 0–4. Inputs are standardized with train-split statistics only;
the test split is evaluated only after selection. The full run took about two
minutes on a laptop CPU. Pass `--data-root DIR` to read
`DIR/processed/model_inputs.parquet` (and the window files the input check
needs) from somewhere other than the default data directory. Outputs, all
Git-ignored under `processed/`: `feedforward_grid.csv` (validation-only grid
results), `feedforward_predictions.parquet`, `feedforward_metrics.csv`
(per seed), `feedforward_summary.csv` (mean ± std over seeds, plus an
"always UP" reference row) and `feedforward_config.json`. No model checkpoints
are saved.
