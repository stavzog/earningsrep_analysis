"""One-time 2024-2025 test evaluation of the frozen models A, B and C.

Run once, after all three models have been tuned with train_models.py:

    python scripts/evaluate_test.py --dataset-commit fd7b4c3

Each model is scored with each of its 5 saved seed models
(outputs/model_tuning/<model>/winner_seeds/); the reported result is the mean
and sample standard deviation of test accuracy across seeds (HANDOFF.md
section 7). Nothing is trained or tuned here. The script refuses to overwrite
an existing result in the selected output directory so the test set is not
accidentally evaluated twice in the normal workflow.

The evaluator checks only the number of seed_*.pt files, not their seed IDs or
whether they came from the same rerun. train_models.py overwrites checkpoints
for the requested seeds but does not remove files for omitted seeds. Repeating
the default rerun (seeds 42-46) overwrites the expected files; a custom seed
list can leave stale files, which may be included if the directory still has
five checkpoints. If using custom seeds, remove the model's winner_seeds
directory before rerunning and evaluating.
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train_models as tm


def load_test(data_dir):
    """Test windows plus test rows of model_inputs, aligned to the windows' order."""
    with np.load(data_dir / "windows_test.npz", allow_pickle=False) as data:
        windows = {k: data[k] for k in ("X", "mask", "y", "event_id", "feature_names")}
    ids = windows["event_id"].astype(str)
    rows = pd.read_parquet(data_dir / tm.INPUTS_FILE, filters=[("split", "==", "test")])
    rows = rows.assign(event_id=rows["event_id"].astype(str))
    if rows["event_id"].duplicated().any() or set(rows["event_id"]) != set(ids):
        raise ValueError("Test events in model_inputs differ from the test windows")
    rows = rows.set_index("event_id").loc[ids].reset_index()
    features = list(windows["feature_names"].astype(str))
    if not np.allclose(rows[features].to_numpy(np.float32), windows["X"][:, -1, :], atol=1e-6):
        raise ValueError("Test features do not match the windows' latest call")
    if not np.array_equal(rows["label"].eq("UP").to_numpy(np.int8), windows["y"]):
        raise ValueError("Test labels do not match the windows")
    return windows, rows, features


def model_inputs(model, checkpoint, windows, rows, window_features):
    features = checkpoint["feature_names"]
    if model == "C":
        X = windows["X"][:, :, [window_features.index(f) for f in features]].astype(np.float32)
        mask = windows["mask"].astype(np.float32)
    else:
        X = rows[features].to_numpy(np.float32)[:, None, :]
        mask = np.ones((len(X), 1), dtype=np.float32)
    mean = np.array(checkpoint["scaler_mean"], dtype=np.float32)
    scale = np.array(checkpoint["scaler_scale"], dtype=np.float32)
    return tm.transform(X, mask, mean, scale), mask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=tm.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=tm.OUTPUT_DIR)
    parser.add_argument("--dataset-commit", default="unknown")
    args = parser.parse_args(argv)

    out_csv = args.output_dir / "test_results.csv"
    if out_csv.exists():
        sys.exit(f"{out_csv} exists: the test set has already been evaluated.")

    windows, rows, window_features = load_test(args.data_dir)
    y = torch.from_numpy(windows["y"].astype(np.float32))
    criterion = nn.BCEWithLogitsLoss()
    per_seed = []
    for model in ("A", "B", "C"):
        paths = sorted((args.output_dir / model / "winner_seeds").glob("seed_*.pt"))
        if len(paths) != len(tm.RERUN_SEEDS):
            raise RuntimeError(f"Expected {len(tm.RERUN_SEEDS)} seed models for {model}")
        for path in paths:
            ckpt = torch.load(path, weights_only=False)
            net = tm.MODELS[model](ckpt["model"]["input_size"], ckpt["hidden_size"])
            net.load_state_dict(ckpt["model_state_dict"])
            X, mask = model_inputs(model, ckpt, windows, rows, window_features)
            loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(mask), y),
                                batch_size=1024)
            loss, accuracy = tm.evaluate(net, loader, criterion)
            with torch.no_grad():
                predicted_up = (net(torch.from_numpy(X), torch.from_numpy(mask)) >= 0).float().mean()
            per_seed.append({"model": model, **ckpt["config"], "seed": ckpt["seed"],
                             "test_loss": loss, "test_accuracy": accuracy,
                             "test_predicted_up": predicted_up.item(),
                             "validation_accuracy": ckpt["validation_accuracy"]})

    results = pd.DataFrame(per_seed)
    summary = results.groupby("model").agg(
        seeds=("seed", "size"),
        mean_test_accuracy=("test_accuracy", "mean"),
        std_test_accuracy=("test_accuracy", "std"),
        mean_test_loss=("test_loss", "mean"),
        mean_test_predicted_up=("test_predicted_up", "mean"),
        mean_validation_accuracy=("validation_accuracy", "mean"),
    ).reset_index()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_csv, index=False)
    summary.to_csv(args.output_dir / "test_summary.csv", index=False)
    tm.write_json(args.output_dir / "test_run_info.json", {
        "data_dir": str(args.data_dir.resolve()),
        "dataset_builder_commit": args.dataset_commit,
        "test_events": int(len(y)), "test_up": int(y.sum()),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "std": "sample standard deviation across seeds (ddof=1)",
    })
    print(f"Test events: {len(y)} ({int(y.sum())} UP)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
