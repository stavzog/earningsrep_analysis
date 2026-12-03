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

## Tune models A, B and C

Needs PyTorch and pandas (plus matplotlib for the loss-curve plots). Run from
the project root after building the model datasets, passing the commit of
`build_model_datasets.py` that produced them:

```sh
python -m pip install torch pandas matplotlib
for model in C A B; do
  python scripts/train_models.py --model $model --stage grid --dataset-commit fd7b4c3
  python scripts/train_models.py --model $model --stage rerun --dataset-commit fd7b4c3
  python scripts/train_models.py --model $model --stage ablation --dataset-commit fd7b4c3
done
python -m unittest discover -s tests -v
```

All three models use the same procedure (`HANDOFF.md` §7):
- `grid` trains 12 configurations (hidden 8/16/32 × learning rate
  0.001/0.0003 × weight decay 0/0.0001) with seed 42.
- `rerun` retrains the 4 lowest-validation-loss configurations, plus the grid
  accuracy winner, with seeds 42–46, applies the selection rule and saves every
  seed's winning model.
- `ablation` retrains the winner without `eps_surprise_feature`.

A and B rows are aligned to the GRU windows' event order, and any mismatch
stops the run. Only training and validation data are read. Outputs go to the
Git-ignored `outputs/model_tuning/<model>/`, with the data directory, file
hashes and dataset-builder commit recorded. Use `--data-dir` if the data
lives elsewhere.

## Evaluate on the test set (once)

After A, B and C are all frozen:

```sh
python scripts/evaluate_test.py --dataset-commit fd7b4c3
```

This scores each model's 5 saved seed models on 2024–2025 and reports the mean
± std of test accuracy. It trains nothing, and it refuses to run again once
`outputs/model_tuning/test_results.csv` exists.

## Results and experiment log

Current results and the history of past experiments are in
[`EXPERIMENTS.md`](EXPERIMENTS.md). Per-model outputs are in `results/model_tuning/`:
- grid and 5-seed results
- the selection record
- the no-EPS ablation
- loss plots
- the 5 final seed checkpoints per model
- the test results

Refresh them after a new run with `python scripts/export_results.py`.
Per-epoch training histories stay in the Git-ignored `outputs/`.
