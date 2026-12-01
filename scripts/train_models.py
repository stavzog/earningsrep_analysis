"""Tune models A, B (feedforward) and C (four-call GRU) with one shared procedure.

Run from the project root after scripts/build_model_datasets.py:

    python scripts/train_models.py --model C --stage grid --dataset-commit fd7b4c3
    python scripts/train_models.py --model C --stage rerun --dataset-commit fd7b4c3
    python scripts/train_models.py --model C --stage ablation --dataset-commit fd7b4c3

and the same for --model A and --model B (HANDOFF.md section 7).

Models:  A  feedforward network on the 16 current-call features
         B  A plus tone_change (17 inputs)
         C  GRU over the last four calls (4 x 16), padded calls masked
Stages:  grid      the 12-configuration grid with seed 42
         rerun     the 4 lowest-loss grid configurations plus the grid accuracy
                   winner, seeds 42-46; applies the selection rule and saves
                   every seed's winning model
         ablation  the selected configuration without eps_surprise_feature

Only training and validation data are read: the test windows are never opened
and test rows of model_inputs.parquet are filtered out on read.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"
OUTPUT_DIR = ROOT / "outputs/model_tuning"
SPLITS = ("train", "validation")  # there is intentionally no test entry
WINDOW_FILES = {split: f"windows_{split}.npz" for split in SPLITS}
INPUTS_FILE = "model_inputs.parquet"
EXTRA_FEATURES = {"A": [], "B": ["tone_change"], "C": []}
ABLATION_DROP = "eps_surprise_feature"

GRID = {"hidden_size": [8, 16, 32], "learning_rate": [1e-3, 3e-4], "weight_decay": [0.0, 1e-4]}
CONFIG_KEYS = list(GRID)
GRID_SEEDS = [42]
RERUN_SEEDS = [42, 43, 44, 45, 46]
TOP_K = 4
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 10
SELECTION_RULE = (
    "lowest mean validation loss across seeds; configurations within one standard "
    "error (sample std / sqrt(n) of the best configuration) are tied and go to the "
    "smallest hidden size, then the lower mean validation loss; validation accuracy "
    "is reported but not used"
)
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


class MaskedGRUClassifier(nn.Module):
    """One-layer GRU; padded (mask 0) steps carry the hidden state over unchanged."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.cell = nn.GRUCell(input_size=input_size, hidden_size=hidden_size)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, inputs, mask):
        hidden = inputs.new_zeros((inputs.shape[0], self.cell.hidden_size))
        for step in range(inputs.shape[1]):
            candidate = self.cell(inputs[:, step, :], hidden)
            hidden = torch.where(mask[:, step].unsqueeze(1).bool(), candidate, hidden)
        return self.output(hidden).squeeze(1)


class FeedForwardClassifier(nn.Module):
    """One hidden ReLU layer and one logit; reads the single (latest) step."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, inputs, mask=None):
        return self.output(torch.relu(self.hidden(inputs[:, -1, :]))).squeeze(1)


MODELS = {"A": FeedForwardClassifier, "B": FeedForwardClassifier, "C": MaskedGRUClassifier}


# ---------------------------------------------------------------- data

def load_windows(data_dir):
    """Train/validation GRU windows; their event order defines every model's rows."""
    windows = {}
    for split in SPLITS:
        with np.load(data_dir / WINDOW_FILES[split], allow_pickle=False) as data:
            windows[split] = {
                "X": data["X"].astype(np.float32),
                "mask": data["mask"].astype(np.float32),
                "y": data["y"].astype(np.float32),
                "event_id": data["event_id"].astype(str),
                "feature_names": data["feature_names"].astype(str),
            }
        w = windows[split]
        X, mask, y = w["X"], w["mask"], w["y"]
        checks = {
            "shape (n, 4, 16)": X.ndim == 3 and X.shape[1:] == (4, 16)
            and mask.shape == X.shape[:2] and y.shape == (len(X),),
            "finite inputs": bool(np.isfinite(X).all()),
            "binary labels and mask": bool(np.isin(y, [0, 1]).all() and np.isin(mask, [0, 1]).all()),
            "oldest-call padding": bool((mask[:, -1] == 1).all() and (mask[:, 1:] >= mask[:, :-1]).all()),
            "zero padded rows": bool((X[mask == 0] == 0).all()),
            "unique event ids": len(set(w["event_id"])) == len(X),
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"{split} windows fail checks: {failed}")
    if not np.array_equal(windows["train"]["feature_names"], windows["validation"]["feature_names"]):
        raise ValueError("Training and validation feature names differ")
    return windows


def load_aligned_inputs(data_dir, windows):
    """model_inputs rows for train/validation, in the windows' event order.

    Fails on any missing, duplicated or extra event, or if the current-call
    features or labels differ from the windows' latest call.
    """
    frame = pd.read_parquet(data_dir / INPUTS_FILE, filters=[("split", "in", list(SPLITS))])
    if not frame["split"].isin(SPLITS).all():
        raise RuntimeError("Rows outside the train/validation splits were read")
    features = list(windows["train"]["feature_names"])
    aligned, checked = {}, {"test": "not loaded"}
    for split in SPLITS:
        w = windows[split]
        rows = frame[frame["split"] == split].assign(event_id=lambda f: f["event_id"].astype(str))
        if rows["event_id"].duplicated().any() or set(rows["event_id"]) != set(w["event_id"]):
            raise ValueError(f"{split}: events in {INPUTS_FILE} differ from the GRU windows")
        rows = rows.set_index("event_id").loc[w["event_id"]].reset_index()
        if not np.allclose(rows[features].to_numpy(np.float32), w["X"][:, -1, :], rtol=0, atol=1e-6):
            raise ValueError(f"{split}: features do not match the windows' latest call")
        if not np.array_equal(rows["label"].eq("UP").to_numpy(np.float32), w["y"]):
            raise ValueError(f"{split}: labels do not match the windows")
        aligned[split] = rows
        checked[split] = {"events": len(rows), "events_features_labels_match_windows": True}
    return aligned, checked


def fit_scaler(X, mask):
    """Mean/std from real (unpadded) training calls only."""
    values = X[mask.astype(bool)]
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1.0
    return mean, scale


def transform(X, mask, mean, scale):
    out = (X - mean[None, None, :]) / scale[None, None, :]
    out[mask == 0] = 0.0
    return out.astype(np.float32)


def prepare_data(data_dir, model, ablation=False):
    windows = load_windows(data_dir)
    window_features = list(windows["train"]["feature_names"])
    features = window_features + EXTRA_FEATURES[model]
    if ablation:
        features.remove(ABLATION_DROP)

    if model == "C":
        keep = [window_features.index(name) for name in features]
        arrays = {s: (windows[s]["X"][:, :, keep], windows[s]["mask"]) for s in SPLITS}
        checked = {"test": "not loaded", **{s: {"events": len(windows[s]["y"])} for s in SPLITS}}
    else:
        aligned, checked = load_aligned_inputs(data_dir, windows)
        arrays = {}
        for s in SPLITS:
            values = aligned[s][features].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"{s} contains non-finite inputs")
            # A length-1 "sequence", so both model types share one training loop.
            arrays[s] = (values[:, None, :], np.ones((len(values), 1), dtype=np.float32))

    mean, scale = fit_scaler(*arrays["train"])
    data = {
        s: TensorDataset(
            torch.from_numpy(transform(X, mask, mean, scale)),
            torch.from_numpy(mask),
            torch.from_numpy(windows[s]["y"]),
        )
        for s, (X, mask) in arrays.items()
    }
    return {**data, "feature_names": features, "scaler_mean": mean, "scaler_scale": scale,
            "events_checked": checked}


# ---------------------------------------------------------------- training

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, masks, labels in loader:
            logits = model(inputs, masks)
            total_loss += criterion(logits, labels).item() * len(labels)
            correct += ((logits >= 0) == (labels >= 0.5)).sum().item()
            total += len(labels)
    return total_loss / total, correct / total


def run_configuration(data, model_name, config, seed, verbose=False):
    """Train one configuration with one seed; early-stop on validation loss."""
    set_seed(seed)
    train_loader = DataLoader(data["train"], batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    train_eval_loader = DataLoader(data["train"], batch_size=1024)
    validation_loader = DataLoader(data["validation"], batch_size=1024)
    input_size = data["train"].tensors[0].shape[2]
    model = MODELS[model_name](input_size, config["hidden_size"])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])

    best = {"epoch": 0, "validation_loss": math.nan, "validation_accuracy": math.nan,
            "train_loss": math.nan, "state": None}
    history, stop_reason, stale = [], "max_epochs", 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for inputs, masks, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            criterion(model(inputs, masks), labels).backward()
            optimizer.step()

        train_loss, train_accuracy = evaluate(model, train_eval_loader, criterion)
        validation_loss, validation_accuracy = evaluate(model, validation_loader, criterion)
        history.append({**config, "seed": seed, "epoch": epoch,
                        "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "validation_loss": validation_loss,
                        "validation_accuracy": validation_accuracy})
        if verbose:
            print(f"    seed={seed} epoch={epoch:3d} train_loss={train_loss:.5f} "
                  f"val_loss={validation_loss:.5f} val_acc={validation_accuracy:.4f}")

        if not (math.isfinite(train_loss) and math.isfinite(validation_loss)):
            stop_reason = "non_finite_loss"
            print(f"  WARNING: non-finite loss for {config} seed={seed} at epoch {epoch}; "
                  "stopping this run", file=sys.stderr)
            break
        if best["state"] is None or validation_loss < best["validation_loss"]:
            best = {"epoch": epoch, "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy, "train_loss": train_loss,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                stop_reason = "early_stopping"
                break

    ok = best["state"] is not None and stop_reason != "non_finite_loss"
    row = {**config, "seed": seed, "input_features": input_size,
           "status": "ok" if ok else "failed", "stop_reason": stop_reason,
           "best_epoch": best["epoch"], "epochs_run": epoch,
           "validation_loss": best["validation_loss"],
           "validation_accuracy": best["validation_accuracy"],
           "train_loss_best_epoch": best["train_loss"],
           "train_loss_last_epoch": history[-1]["train_loss"]}
    return {"row": row, "history": history, "state_dict": best["state"]}


def run_many(data, model_name, configs, seeds, verbose=False):
    runs = []
    total = len(configs) * len(seeds)
    for i, (config, seed) in enumerate(itertools.product(configs, seeds), start=1):
        run = run_configuration(data, model_name, config, seed, verbose)
        r = run["row"]
        print(f"[{i}/{total}] {model_name} {config} seed={seed} {r['status']} "
              f"best_epoch={r['best_epoch']} val_loss={r['validation_loss']:.5f} "
              f"val_acc={r['validation_accuracy']:.4f}", flush=True)
        runs.append(run)
    return runs


# ---------------------------------------------------------------- selection

def config_from_row(row):
    return {"hidden_size": int(row["hidden_size"]), "learning_rate": float(row["learning_rate"]),
            "weight_decay": float(row["weight_decay"])}


def same_config(row, config):
    return all(np.isclose(float(row[k]), float(config[k])) for k in CONFIG_KEYS)


def summarize(results):
    """Per-configuration mean/std over seeds; failed runs are counted, not averaged."""
    rows = []
    for config, group in results.groupby(CONFIG_KEYS, sort=False):
        ok = group[group["status"] == "ok"]
        n = len(ok)
        std = ok["validation_loss"].std(ddof=1) if n > 1 else math.nan
        rows.append({
            **dict(zip(CONFIG_KEYS, config)), "seeds": len(group), "ok_seeds": n,
            "mean_validation_loss": ok["validation_loss"].mean(),
            "std_validation_loss": std,
            "se_validation_loss": std / math.sqrt(n) if n > 1 else math.nan,
            "mean_validation_accuracy": ok["validation_accuracy"].mean(),
            "std_validation_accuracy": ok["validation_accuracy"].std(ddof=1) if n > 1 else math.nan,
            "mean_best_epoch": ok["best_epoch"].mean(),
            "mean_train_loss_best_epoch": ok["train_loss_best_epoch"].mean(),
            "mean_train_loss_last_epoch": ok["train_loss_last_epoch"].mean(),
        })
    return pd.DataFrame(rows)


def select_winner(summary):
    """HANDOFF.md rule: lowest mean validation loss; one-SE ties go to the smaller model."""
    complete = summary["ok_seeds"] == summary["seeds"]
    eligible = summary[complete]
    if eligible.empty:
        raise RuntimeError("No configuration completed every seed")
    best = eligible.loc[eligible["mean_validation_loss"].idxmin()]
    se = best["se_validation_loss"]
    threshold = best["mean_validation_loss"] + (0.0 if math.isnan(se) else se)
    tied = eligible[eligible["mean_validation_loss"] <= threshold]
    winner = tied.sort_values(["hidden_size", "mean_validation_loss"]).iloc[0]
    return {
        "winner": config_from_row(winner),
        "lowest_mean_validation_loss": config_from_row(best),
        "one_se": float(se), "tie_threshold": float(threshold),
        "tied_configs": [config_from_row(r) for _, r in tied.iterrows()],
        "excluded_incomplete": [config_from_row(r) for _, r in summary[~complete].iterrows()],
        "rule": SELECTION_RULE,
    }


def rerun_candidates(grid_results, top_k):
    """Top-k grid configurations by validation loss, plus the grid accuracy winner."""
    ranked = summarize(grid_results)
    ranked = ranked[ranked["ok_seeds"] > 0]
    by_loss = ranked.sort_values("mean_validation_loss", kind="stable")
    candidates = [config_from_row(r) for _, r in by_loss.head(top_k).iterrows()]
    by_accuracy = ranked.sort_values(["mean_validation_accuracy", "mean_validation_loss"],
                                     ascending=[False, True], kind="stable")
    accuracy_pick = config_from_row(by_accuracy.iloc[0])
    if not any(same_config(c, accuracy_pick) for c in candidates):
        candidates.append(accuracy_pick)
    return candidates


# ---------------------------------------------------------------- outputs

def provenance(args):
    files = dict(WINDOW_FILES, **({} if args.model == "C" else {"inputs": INPUTS_FILE}))

    def git(*cmd):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    data_dir = args.data_dir.resolve()
    return {
        "data_dir": str(data_dir),
        "dataset_builder_commit": args.dataset_commit,
        "data_sha256": {name: hashlib.sha256((data_dir / f).read_bytes()).hexdigest()
                        for name, f in files.items()},
        "training_code_commit": git("rev-parse", "--short", "HEAD"),
        "training_code_dirty": bool(git("status", "--porcelain", "--", "scripts")),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "test_split_loaded": False,
    }


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def plot_loss_curves(history, model_name, config, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for color, (seed, group) in zip(SEED_COLORS * 2, history.groupby("seed")):
        axes[0].plot(group["epoch"], group["train_loss"], color=color, lw=2, label=f"seed {seed}")
        axes[1].plot(group["epoch"], group["validation_loss"], color=color, lw=2)
        best = group.loc[group["validation_loss"].idxmin()]
        axes[1].plot(best["epoch"], best["validation_loss"], "o", color=color, ms=8,
                     markeredgecolor="white", markeredgewidth=2)
    for ax, title in zip(axes, ["Training loss", "Validation loss (2023)"]):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", color="#e5e5e0", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("BCE loss")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Model {model_name}: hidden {config['hidden_size']}, "
                 f"lr {config['learning_rate']:g}, weight decay {config['weight_decay']:g} "
                 "(dot = kept epoch)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def checkpoint(run, args, winner, selection, data, info):
    row = run["row"]
    return {
        "model_state_dict": run["state_dict"],
        "model": {"name": args.model, "class": MODELS[args.model].__name__,
                  "input_size": row["input_features"]},
        "config": winner, **winner,
        "best_epoch": row["best_epoch"], "seed": row["seed"],
        "feature_names": data["feature_names"],
        "scaler_mean": data["scaler_mean"].tolist(),
        "scaler_scale": data["scaler_scale"].tolist(),
        "validation_loss": row["validation_loss"],
        "validation_accuracy": row["validation_accuracy"],
        "selection": selection,
        "training": {"optimizer": "Adam", "loss": "BCEWithLogitsLoss", "batch_size": BATCH_SIZE,
                     "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE},
        "events_checked": data["events_checked"],
        "provenance": info,
    }


# ---------------------------------------------------------------- stages

def save_runs(runs, out, prefix, extra=None):
    results = pd.DataFrame([r["row"] for r in runs])
    if extra:
        for i, (key, value) in enumerate(extra.items()):
            results.insert(len(CONFIG_KEYS) + i, key, value)
    history = pd.DataFrame([h for r in runs for h in r["history"]])
    results.to_csv(out / f"{prefix}_results.csv", index=False)
    history.to_csv(out / f"{prefix}_history.csv", index=False)
    return results, history


def stage_grid(args, data, info, out):
    configs = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    save_runs(run_many(data, args.model, configs, args.seeds, args.verbose), out, "grid")
    write_json(out / "grid_run_info.json", {**info, "grid": GRID, "seeds": args.seeds})


def stage_rerun(args, data, info, out):
    configs = rerun_candidates(pd.read_csv(out / "grid_results.csv"), args.top_k)
    print(f"Rerunning {len(configs)} configurations with seeds {args.seeds}")
    runs = run_many(data, args.model, configs, args.seeds, args.verbose)
    results, history = save_runs(runs, out, "rerun")
    summary = summarize(results)
    summary.to_csv(out / "rerun_summary.csv", index=False)
    selection = select_winner(summary)
    winner = selection["winner"]
    write_json(out / "selection.json", {**selection, "seeds": args.seeds,
                                        "candidates": configs, "provenance": info})

    # Every seed's winning model is kept: the test result is their mean and std.
    (out / "winner_seeds").mkdir(exist_ok=True)
    for run in runs:
        if same_config(run["row"], winner):
            payload = checkpoint(run, args, winner, selection, data, info)
            torch.save(payload, out / "winner_seeds" / f"seed_{run['row']['seed']}.pt")
            if run["row"]["seed"] == args.seeds[0]:
                torch.save(payload, out / "best_model.pt")

    winner_history = history[[same_config(h, winner) for _, h in history.iterrows()]]
    plot_loss_curves(winner_history, args.model, winner, out / "winner_loss_curves.png")
    print(f"\nSelected {winner} ({SELECTION_RULE})")


def stage_ablation(args, data, info, out):
    config = json.loads((out / "selection.json").read_text())["winner"]
    runs = run_many(data, args.model, [config], args.seeds, args.verbose)
    results, _ = save_runs(runs, out, "ablation", {"dropped_features": ABLATION_DROP})
    summary = summarize(results).assign(model=f"without {ABLATION_DROP}")
    full = pd.read_csv(out / "rerun_results.csv")
    matches = full.apply(lambda r: same_config(r, config), axis=1)
    full = full[matches & full["seed"].isin(args.seeds)]
    if not full.empty:
        summary = pd.concat([summarize(full).assign(model="all features"), summary])
    summary.to_csv(out / "ablation_summary.csv", index=False)
    write_json(out / "ablation_run_info.json", {**info, "config": config, "seeds": args.seeds,
                                                "feature_names": data["feature_names"]})
    print(summary.to_string(index=False))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--stage", choices=["grid", "rerun", "ablation"], default="grid")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="outputs go to <output-dir>/<model>/")
    parser.add_argument("--dataset-commit", default="unknown",
                        help="commit of build_model_datasets.py that built the data")
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="default: 42 for grid, 42-46 otherwise")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--verbose", action="store_true", help="print every epoch")
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = GRID_SEEDS if args.stage == "grid" else RERUN_SEEDS
    return args


def main(argv=None):
    args = parse_args(argv)
    data = prepare_data(args.data_dir, args.model, ablation=args.stage == "ablation")
    out = args.output_dir / args.model
    out.mkdir(parents=True, exist_ok=True)
    info = {**provenance(args), "model": args.model, "feature_names": data["feature_names"],
            "events_checked": data["events_checked"]}
    {"grid": stage_grid, "rerun": stage_rerun, "ablation": stage_ablation}[args.stage](
        args, data, info, out)
    print(f"Outputs in {out}\nThe test split was not loaded or evaluated.")


if __name__ == "__main__":
    main()
