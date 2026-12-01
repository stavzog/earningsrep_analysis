"""Run the B0-B3 baseline predictors on the shared chronological splits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[1]
# data/raw may be a link to the local data directory; resolve it so interim
# and processed artifacts use the same data root.
DATA_ROOT = (ROOT / "data/raw").resolve().parent
INPUT_PATH = DATA_ROOT / "processed/model_inputs.parquet"
OUTPUT_DIR = DATA_ROOT / "processed"

SEED = 42
EPS_CAP = 100.0
EPS_SCALE = 2 * EPS_CAP
LOGISTIC_C = 1.0
THRESHOLD = 0.5
SPLITS = ("train", "validation", "test")
SECTIONS = ("prepared_remarks", "analyst_questions", "management_answers")
VALUES = (
    "mean_positive",
    "mean_negative",
    "mean_neutral",
    "std_net_tone",
    "negative_share",
)
FEATURES = [f"{section}_{value}" for section in SECTIONS for value in VALUES]
FEATURES.append("eps_surprise_feature")
MODEL_COLUMNS = {
    "B0": "b0_prediction",
    "B1": "b1_prediction",
    "B2": "b2_prediction",
    "B3": "b3_prediction",
}


def split_for_year(year):
    """Return the agreed split for an event year, or None outside the study."""
    if 2015 <= year <= 2022:
        return "train"
    if year == 2023:
        return "validation"
    if 2024 <= year <= 2025:
        return "test"
    return None


def scale_surprise(values):
    """Map the capped surprise range [-100, 100] linearly to [0, 1]."""
    values = np.asarray(values, dtype=np.float64)
    return (np.clip(values, -EPS_CAP, EPS_CAP) + EPS_CAP) / EPS_SCALE


def predict_random(event_ids, seed=SEED):
    """Generate seeded predictions independent of input row ordering."""
    event_ids = np.asarray(event_ids, dtype=str)
    if len(np.unique(event_ids)) != len(event_ids):
        raise ValueError("event_id values must be unique")

    order = np.argsort(event_ids, kind="stable")
    predictions = np.empty(len(event_ids), dtype=np.int8)
    predictions[order] = np.random.default_rng(seed).integers(
        0, 2, size=len(event_ids), dtype=np.int8
    )
    return predictions


def predict_eps_rule(surprise):
    """B1: positive EPS surprise predicts UP; zero or negative predicts DOWN."""
    return (np.asarray(surprise) > 0).astype(np.int8)


def predict_tone_rule(tone_change):
    """B2: a positive management-tone change predicts UP; otherwise DOWN."""
    return (np.asarray(tone_change) > 0).astype(np.int8)


def feature_matrix(frame):
    """Return the 16 B3 inputs, with capped EPS surprise mapped to [0, 1]."""
    values = frame[FEATURES].to_numpy(dtype=np.float64, copy=True)
    values[:, -1] = scale_surprise(values[:, -1])
    return values


def validate_inputs(frame, data_root):
    """Check schema, chronological split, and alignment with GRU windows."""
    required = {"event_id", "call_date", "split", "label", "tone_change", *FEATURES}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"model_inputs.parquet is missing columns: {sorted(missing)}")
    if not frame["event_id"].is_unique:
        raise ValueError("event_id values in model_inputs.parquet are not unique")
    if frame[FEATURES + ["tone_change"]].isna().any().any():
        raise ValueError("Model inputs contain missing feature values")

    sentiment = frame[FEATURES[:-1]].to_numpy(dtype=np.float64)
    surprise = frame["eps_surprise_feature"].to_numpy(dtype=np.float64)
    tone_change = frame["tone_change"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(sentiment).all()
        or not np.isfinite(surprise).all()
        or not np.isfinite(tone_change).all()
    ):
        raise ValueError("Model inputs contain non-finite values")
    if ((sentiment < 0) | (sentiment > 1)).any():
        raise ValueError("FinBERT features must be in [0, 1]")
    if ((surprise < -EPS_CAP) | (surprise > EPS_CAP)).any():
        raise ValueError("EPS surprise must already be capped to [-100, 100]")
    if not frame["label"].isin(["UP", "DOWN"]).all():
        raise ValueError("Labels must be UP or DOWN")

    dates = pd.to_datetime(frame["call_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("call_date contains invalid dates")
    expected_splits = dates.dt.year.map(split_for_year)
    if expected_splits.isna().any():
        raise ValueError("Events fall outside the agreed 2015-2025 study window")
    if not np.array_equal(
        frame["split"].astype(str).to_numpy(),
        expected_splits.astype(str).to_numpy(),
    ):
        raise ValueError("Stored split assignments do not match event-date splits")

    by_id = frame.assign(event_id=frame["event_id"].astype(str)).set_index("event_id")
    for split in SPLITS:
        path = data_root / f"processed/windows_{split}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing GRU window file: {path}")
        expected = by_id.loc[by_id["split"] == split]
        with np.load(path, allow_pickle=False) as windows:
            X = windows["X"]
            mask = windows["mask"]
            y = windows["y"]
            event_ids = windows["event_id"].astype(str)
            names = windows["feature_names"].tolist()

        if names != FEATURES:
            raise ValueError(f"{path.name} has an unexpected feature schema")
        if X.shape != (len(expected), 4, len(FEATURES)):
            raise ValueError(f"{path.name} has an unexpected X shape: {X.shape}")
        if mask.shape != (len(expected), 4) or y.shape != (len(expected),):
            raise ValueError(f"{path.name} has inconsistent array shapes")
        if len(np.unique(event_ids)) != len(event_ids):
            raise ValueError(f"{path.name} contains duplicate event IDs")
        if set(event_ids) != set(expected.index):
            raise ValueError(f"{path.name} event IDs do not match model inputs")
        if not np.isfinite(X).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{path.name} contains invalid window values")
        if (X[mask == 0] != 0).any() or not (mask[:, -1] == 1).all():
            raise ValueError(f"{path.name} has invalid zero-padding or masks")

        ordered = expected.loc[event_ids]
        expected_y = ordered["label"].eq("UP").to_numpy(dtype=np.int8)
        expected_current = ordered[FEATURES].to_numpy(dtype=np.float32)
        if not np.array_equal(y, expected_y):
            raise ValueError(f"{path.name} labels do not align with model inputs")
        if not np.allclose(X[:, -1, :], expected_current, rtol=0, atol=1e-6):
            raise ValueError(f"{path.name} current-call features do not align")


def fit_logistic(train_frame):
    """Fit B3 on training rows only using L2-regularized logistic regression."""
    if not train_frame["split"].eq("train").all():
        raise ValueError("B3 may only be fit on training rows")
    y_train = train_frame["label"].eq("UP").to_numpy(dtype=np.int8)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training labels must contain both classes")

    model = LogisticRegression(
        C=LOGISTIC_C,
        solver="lbfgs",
        max_iter=1000,
        random_state=SEED,
    )
    model.fit(feature_matrix(train_frame), y_train)
    return model


def make_metrics(frame, predictions):
    """Summarize class balance and accuracy for every model and split."""
    rows = []
    actual = frame["label"].eq("UP").to_numpy(dtype=np.int8)
    for model_name, column in MODEL_COLUMNS.items():
        predicted = predictions[column].to_numpy(dtype=np.int8)
        for split in SPLITS:
            keep = frame["split"].eq(split).to_numpy()
            y_true = actual[keep]
            y_pred = predicted[keep]
            rows.append({
                "model": model_name,
                "split": split,
                "events": int(keep.sum()),
                "true_up": int(y_true.sum()),
                "true_down": int(len(y_true) - y_true.sum()),
                "predicted_up": int(y_pred.sum()),
                "predicted_down": int(len(y_pred) - y_pred.sum()),
                "accuracy": float(np.mean(y_true == y_pred)),
            })
    return pd.DataFrame(rows)


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing model inputs: {INPUT_PATH}")
    frame = pd.read_parquet(INPUT_PATH)
    validate_inputs(frame, DATA_ROOT)

    predictions = pd.DataFrame({
        "event_id": frame["event_id"].astype(str),
        "split": frame["split"],
        "label": frame["label"],
        "b0_prediction": predict_random(frame["event_id"]),
        "b1_prediction": predict_eps_rule(frame["eps_surprise_feature"]),
        "b2_prediction": predict_tone_rule(frame["tone_change"]),
    })

    train = frame["split"].eq("train").to_numpy()
    model = fit_logistic(frame.loc[train])
    probabilities = model.predict_proba(feature_matrix(frame))[:, 1]
    predictions["b3_up_probability"] = probabilities
    predictions["b3_prediction"] = (probabilities >= THRESHOLD).astype(np.int8)

    metrics = make_metrics(frame, predictions)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(OUTPUT_DIR / "baseline_predictions.parquet", index=False)
    metrics.to_csv(OUTPUT_DIR / "baseline_metrics.csv", index=False)
    config = {
        "random_seed": SEED,
        "random_assignment": "seeded, event_id-sorted 50/50 draws",
        "prediction_encoding": "1=UP, 0=DOWN",
        "b1_rule": "eps_surprise_feature > 0 -> UP; otherwise DOWN",
        "b2_rule": "tone_change > 0 -> UP; otherwise DOWN",
        "b3_features": FEATURES,
        "b3_eps_transform": "(clip(surprise, -100, 100) + 100) / 200",
        "b3_regularization": "L2",
        "b3_C": LOGISTIC_C,
        "b3_threshold": THRESHOLD,
        "b3_fit_split": "train",
        "data_split": {
            "train": "2015-2022",
            "validation": "2023",
            "test": "2024-2025",
        },
        "input_rows": int(len(frame)),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    with (OUTPUT_DIR / "baseline_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(metrics.to_string(index=False, formatters={"accuracy": "{:.4f}".format}))
    print(f"\nSaved predictions, metrics, and config under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
