"""Train and evaluate feedforward models A and B on the chronological splits.

Model A uses the 16 current-call inputs. Model B uses the same 16 inputs plus
``tone_change`` (17 inputs). Both share one architecture/training
configuration, chosen from a small grid by the lowest 2023 validation loss
averaged over both models and all seeds. The test split is evaluated only
after that selection is made.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from run_baselines import (
    DATA_ROOT,
    FEATURES,
    SPLITS,
    scale_surprise,
    validate_inputs,
)


MODEL_FEATURES = {
    "A": list(FEATURES),
    "B": list(FEATURES) + ["tone_change"],
}
SEEDS = (0, 1, 2, 3, 4)
THRESHOLD = 0.5
GRID = {
    "hidden_sizes": [(32, 16), (64, 32)],
    "dropout": [0.2, 0.4],
    "learning_rate": [1e-3, 3e-4],
}
FIXED = {
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 200,
    "patience": 20,
}


def grid_configs(grid=GRID, fixed=FIXED):
    """Expand the hyperparameter grid into a list of full configurations."""
    keys = list(grid)
    configs = []
    for values in itertools.product(*(grid[key] for key in keys)):
        config = dict(zip(keys, values))
        config.update(fixed)
        configs.append(config)
    return configs


def config_name(config):
    hidden = "x".join(str(size) for size in config["hidden_sizes"])
    return f"h{hidden}_d{config['dropout']}_lr{config['learning_rate']:g}"


def raw_inputs(frame, model_name):
    """Return the unscaled inputs for a model, EPS mapped to [0, 1] as in B3."""
    columns = MODEL_FEATURES[model_name]
    values = frame[columns].to_numpy(dtype=np.float64, copy=True)
    eps_index = columns.index("eps_surprise_feature")
    values[:, eps_index] = scale_surprise(values[:, eps_index])
    return values


class Standardizer:
    """Per-feature standardization fitted on training rows only."""

    def fit(self, values, splits):
        splits = np.asarray(splits)
        if not (splits == "train").all():
            raise ValueError("The standardizer may only be fit on training rows")
        self.mean_ = values.mean(axis=0)
        std = values.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, values):
        return (values - self.mean_) / self.std_


class FeedForward(nn.Module):
    """ReLU MLP with dropout and a single logit output."""

    def __init__(self, n_inputs, hidden_sizes, dropout):
        super().__init__()
        layers = []
        size = n_inputs
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout)]
            size = hidden
        layers.append(nn.Linear(size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32))
    return torch.sigmoid(logits).numpy().astype(np.float64)


def train_model(X_train, y_train, X_val, y_val, config, seed):
    """Train one network with early stopping on validation loss.

    Returns the model restored to its best-validation-loss weights and a dict
    with the best epoch, best validation loss and epochs run.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    model = FeedForward(X_train.shape[1], config["hidden_sizes"], config["dropout"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    loss_fn = nn.BCEWithLogitsLoss()

    X_tr = torch.as_tensor(X_train, dtype=torch.float32)
    y_tr = torch.as_tensor(y_train, dtype=torch.float32)
    X_va = torch.as_tensor(X_val, dtype=torch.float32)
    y_va = torch.as_tensor(y_val, dtype=torch.float32)

    best_loss = np.inf
    best_epoch = 0
    best_state = None
    epochs_run = 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(X_tr), generator=generator)
        for start in range(0, len(order), config["batch_size"]):
            batch = order[start:start + config["batch_size"]]
            optimizer.zero_grad()
            loss = loss_fn(model(X_tr[batch]), y_tr[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va), y_va))
        epochs_run = epoch
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break

    model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "epochs_run": epochs_run,
    }


def prepare_model_data(frame, model_name):
    """Scale a model's inputs with training-split statistics only."""
    values = raw_inputs(frame, model_name)
    splits = frame["split"].astype(str).to_numpy()
    train = splits == "train"
    scaler = Standardizer().fit(values[train], splits[train])
    return scaler.transform(values), scaler


def select_config(grid_results):
    """Pick the config with the lowest validation loss averaged over models and seeds."""
    means = grid_results.groupby("config")["best_val_loss"].mean()
    return means.idxmin(), means


def make_metrics(frame, predictions):
    """Per-model, per-seed, per-split accuracy and class balance."""
    rows = []
    for (model_name, seed), group in predictions.groupby(["model", "seed"], dropna=False):
        group = group.set_index("event_id").loc[frame["event_id"].astype(str)]
        actual = frame["label"].eq("UP").to_numpy(dtype=np.int8)
        predicted = group["prediction"].to_numpy(dtype=np.int8)
        for split in SPLITS:
            keep = frame["split"].eq(split).to_numpy()
            y_true = actual[keep]
            y_pred = predicted[keep]
            rows.append({
                "model": model_name,
                "seed": seed,
                "split": split,
                "events": int(keep.sum()),
                "true_up": int(y_true.sum()),
                "true_down": int(len(y_true) - y_true.sum()),
                "predicted_up": int(y_pred.sum()),
                "predicted_down": int(len(y_pred) - y_pred.sum()),
                "accuracy": float(np.mean(y_true == y_pred)),
            })
    return pd.DataFrame(rows)


def summarize(metrics):
    """Mean and population std of accuracy across seeds."""
    return (
        metrics.groupby(["model", "split"], sort=False)["accuracy"]
        .agg(seeds="count", accuracy_mean="mean", accuracy_std=lambda s: s.std(ddof=0))
        .reset_index()
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Directory holding processed/model_inputs.parquet and the window files",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = args.data_root.resolve()
    input_path = data_root / "processed/model_inputs.parquet"
    output_dir = data_root / "processed"
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing model inputs: {input_path}")

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    frame = pd.read_parquet(input_path)
    validate_inputs(frame, data_root)
    frame = frame.assign(event_id=frame["event_id"].astype(str)).reset_index(drop=True)

    splits = frame["split"].to_numpy()
    train = splits == "train"
    val = splits == "validation"
    y = frame["label"].eq("UP").to_numpy(dtype=np.float32)

    scaled = {}
    scalers = {}
    for model_name in MODEL_FEATURES:
        scaled[model_name], scalers[model_name] = prepare_model_data(frame, model_name)

    # Grid search: train/validation only. Keep fitted models in memory so the
    # selected configuration can be evaluated on test without retraining.
    configs = grid_configs()
    grid_rows = []
    fitted = {}
    started = time.time()
    for config in configs:
        name = config_name(config)
        for model_name in MODEL_FEATURES:
            X = scaled[model_name]
            for seed in SEEDS:
                model, info = train_model(X[train], y[train], X[val], y[val], config, seed)
                val_prob = predict_proba(model, X[val])
                val_acc = float(np.mean((val_prob >= THRESHOLD) == (y[val] == 1)))
                fitted[(name, model_name, seed)] = model
                grid_rows.append({
                    "config": name,
                    "model": model_name,
                    "seed": seed,
                    **info,
                    "val_accuracy": val_acc,
                })
                print(
                    f"{name} {model_name} seed={seed} best_epoch={info['best_epoch']} "
                    f"val_loss={info['best_val_loss']:.5f} val_acc={val_acc:.4f}"
                )
    grid_results = pd.DataFrame(grid_rows)
    selected, mean_val_loss = select_config(grid_results)
    selected_config = next(c for c in configs if config_name(c) == selected)
    print(f"\nSelected config (lowest mean validation loss): {selected}")

    # Final evaluation of the selected configuration on every split.
    prediction_frames = []
    for model_name in MODEL_FEATURES:
        for seed in SEEDS:
            prob = predict_proba(fitted[(selected, model_name, seed)], scaled[model_name])
            prediction_frames.append(pd.DataFrame({
                "event_id": frame["event_id"],
                "split": frame["split"],
                "label": frame["label"],
                "model": model_name,
                "seed": seed,
                "up_probability": prob,
                "prediction": (prob >= THRESHOLD).astype(np.int8),
            }))
    prediction_frames.append(pd.DataFrame({
        "event_id": frame["event_id"],
        "split": frame["split"],
        "label": frame["label"],
        "model": "ALWAYS_UP",
        "seed": -1,
        "up_probability": 1.0,
        "prediction": np.ones(len(frame), dtype=np.int8),
    }))
    predictions = pd.concat(prediction_frames, ignore_index=True)

    metrics = make_metrics(frame, predictions)
    summary = summarize(metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    grid_results.to_csv(output_dir / "feedforward_grid.csv", index=False)
    predictions.to_parquet(output_dir / "feedforward_predictions.parquet", index=False)
    metrics.to_csv(output_dir / "feedforward_metrics.csv", index=False)
    summary.to_csv(output_dir / "feedforward_summary.csv", index=False)
    config_out = {
        "models": {name: cols for name, cols in MODEL_FEATURES.items()},
        "always_up_reference": "predicts UP for every event (not an agreed baseline)",
        "eps_transform": "(clip(surprise, -100, 100) + 100) / 200, then standardized",
        "standardization": "per-feature mean/std fitted on the train split only",
        "architecture": "Linear-ReLU-Dropout per hidden layer, single logit output",
        "loss": "BCEWithLogitsLoss",
        "optimizer": "Adam",
        "grid": {k: [list(v) if isinstance(v, tuple) else v for v in vals]
                 for k, vals in GRID.items()},
        "fixed": FIXED,
        "early_stopping": "validation BCE loss; restore best-epoch weights",
        "selection": "config with lowest validation loss averaged over A, B and all seeds",
        "selected_config": selected,
        "selected_hyperparameters": {
            k: list(v) if isinstance(v, tuple) else v for k, v in selected_config.items()
        },
        "mean_validation_loss_by_config": mean_val_loss.round(6).to_dict(),
        "seeds": list(SEEDS),
        "threshold": THRESHOLD,
        "prediction_encoding": "1=UP, 0=DOWN",
        "data_split": {"train": "2015-2022", "validation": "2023", "test": "2024-2025"},
        "input_rows": int(len(frame)),
        "split_rows": frame["split"].value_counts().to_dict(),
        "device": "cpu, torch deterministic algorithms, 1 thread",
        "runtime_seconds": round(time.time() - started, 1),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    with (output_dir / "feedforward_config.json").open("w", encoding="utf-8") as f:
        json.dump(config_out, f, indent=2)

    print()
    print(summary.to_string(
        index=False,
        formatters={"accuracy_mean": "{:.4f}".format, "accuracy_std": "{:.4f}".format},
    ))
    print(f"\nSaved grid, predictions, metrics, summary, and config under {output_dir}")


if __name__ == "__main__":
    main()
