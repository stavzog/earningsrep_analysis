# Reproducing the experiments

This guide describes how to rebuild the data and rerun the models. Run commands
from the repository root. Shell loops below use POSIX syntax (macOS, Linux, or
WSL). Install the project dependencies in the Python environment used for the
project:

```sh
python -m pip install -r requirements.txt
```

Raw data, intermediate files, and run outputs are stored in Git-ignored
directories. Do not commit these datasets or event-level predictions.

## 1. Download raw data

```sh
python scripts/download_raw_data.py
```

The script downloads transcripts and adjusted prices to `data/raw/`. It
includes RSP and requests prices from 2013-12-01 up to (but not including)
2025-06-01.

## 2. Prepare event labels and EPS features

Download EPS history before preparing event labels. The label script uses
Yahoo earnings times to correct implausible transcript timestamps.

```sh
python scripts/download_eps.py
python scripts/prepare_event_labels.py
python scripts/validate_event_labels.py
python scripts/match_eps_to_events.py
```

The scripts write an event-label audit, eligible labels, and EPS features under
`data/interim/` and `data/processed/`. `validate_event_labels.py` checks
calendar alignment, returns, labels, and representative samples.

## 3. Split transcripts into sections

```sh
python scripts/split_transcript_sections.py
```

This writes prepared remarks, analyst questions, and management answers for
each transcript to `data/interim/transcript_sections.parquet`.

## 4. Extract FinBERT features

```sh
python scripts/finbert_features.py
```

The script scores each eligible event call and up to four previous calls. It
caches chunk scores in `data/interim/finbert_chunks/` and writes the call-level
features to `data/interim/finbert_features.parquet`. A full run took about six
hours on an Apple M3 GPU. For a small smoke test, use:

```sh
python scripts/finbert_features.py --max-calls 50
```

## 5. Build model datasets

```sh
python scripts/build_model_datasets.py
```

This joins labels, EPS surprise, and FinBERT features into
`data/processed/model_inputs.parquet` and
`data/processed/windows_{train,validation,test}.npz`. It does not apply
scaling; learned transformations must be fit on the training split only.

## 6. Run the baselines

```sh
python scripts/run_baselines.py
```

The script runs baselines B0–B3 on the same chronological event splits and
writes predictions, metrics, and configuration under `data/processed/`.

## 7. Tune models A, B, and C

```sh
for model in C A B; do
  for stage in grid rerun ablation; do
    python scripts/train_models.py \
      --model "$model" \
      --stage "$stage"
  done
done
```

For each model, run the stages in order:

- `grid` screens 12 configurations with seed 42.
- `rerun` evaluates the top configurations using seeds 42–46 and applies the
  agreed validation-loss selection rule.
- `ablation` retrains the selected configuration without EPS surprise.

Training reads only training and validation data. It does not load the test
split. Run the unit tests with:

```sh
python -m unittest discover -s tests -v
```

Outputs are saved under the Git-ignored `outputs/model_tuning/`. Use
`--data-dir` if the processed data are stored elsewhere.

## 8. Evaluate the test set once

After A, B, and C are frozen, run the final test evaluation:

```sh
python scripts/evaluate_test.py
```

This scores each model's five saved seed models on 2024–2025 and reports the
mean and standard deviation of test accuracy. It trains nothing. The script
refuses to run if `outputs/model_tuning/test_results.csv` already exists; do
not remove that file just to rerun a test evaluation.

## 9. Export curated results

After reviewing a new run, export its selected results to `results/`:

```sh
python scripts/export_results.py
```

The export includes curated tables, plots, selection records, provenance, and
the saved seed checkpoints. Per-epoch histories, datasets, and event-level
predictions remain uncommitted.

## 10. Derive aggregate test confusion counts

After the curated test results are available, run:

```sh
python scripts/summarize_test_confusion.py
```

This reads only `results/model_tuning/test_results.csv` and
`results/model_tuning/test_run_info.json`. It derives one confusion matrix per
saved seed model and writes
`results/model_tuning/test_confusion_by_seed.csv`. It does not load test data,
rerun inference, or produce event-level predictions.

The assignment also requires copies of result figures in the top-level
`figures/` folder. If training figures are regenerated, copy the updated
`winner_loss_curves.png` from each model's `results/model_tuning/<model>/`
folder to `figures/model_<model>_loss_curves.png`.
