"""Build the model datasets: current-call inputs, tone change and GRU windows."""

# Run from the project root after finbert_features.py:
# python scripts/build_model_datasets.py

from pathlib import Path

import numpy as np
import pandas as pd

from match_eps_to_events import load_eps, match_eps, split_name, to_et_date


ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "data/processed/eligible_event_labels.parquet"
AUDIT_PATH = ROOT / "data/interim/event_labels_audit.parquet"
SECTIONS_PATH = ROOT / "data/interim/transcript_sections.parquet"
FINBERT_PATH = ROOT / "data/interim/finbert_features.parquet"
OUTPUT_DIR = ROOT / "data/processed"

SECTIONS = ["prepared_remarks", "analyst_questions", "management_answers"]
VALUES = [
    "mean_positive",
    "mean_negative",
    "mean_neutral",
    "std_net_tone",
    "negative_share",
]
INPUTS = [f"{s}_{v}" for s in SECTIONS for v in VALUES] + ["eps_surprise_feature"]
WINDOW = 4  # the event's call and its 3 previous calls
SPLITS = ["train", "validation", "test"]


def load_calls():
    """Every scored call with its 16 inputs, in date order per ticker.

    EPS is matched to every scored call (eligible events and previous calls)
    with the same rule as match_eps_to_events.py.
    """
    calls = pd.read_parquet(FINBERT_PATH)
    audit = pd.read_parquet(
        AUDIT_PATH, columns=["transcript_row", "call_time_used_et"]
    )
    calls = calls.merge(audit, on="transcript_row", how="left")
    # Calls before 2015 are not in the audit, and suspicious timestamps have
    # no corrected time; both use the transcript timestamp.
    corrected = to_et_date(calls["call_time_used_et"])
    calls["call_date"] = corrected.fillna(to_et_date(calls["date"]))
    calls, _ = match_eps(calls, load_eps(), "transcript_row")
    return calls


def call_times():
    """Call time in ET for every transcript: the corrected time where the
    audit has one, otherwise the transcript timestamp (calls before 2015 and
    suspicious timestamps)."""
    sections = pd.read_parquet(
        SECTIONS_PATH, columns=["transcript_row", "symbol", "date"]
    )
    audit = pd.read_parquet(
        AUDIT_PATH, columns=["transcript_row", "call_time_used_et"]
    )
    sections = sections.merge(audit, on="transcript_row", how="left")
    transcript_time = pd.to_datetime(sections["date"]).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    sections["call_time"] = sections["call_time_used_et"].fillna(transcript_time)
    return sections


def previous_rows(sections):
    """For each transcript row, the rows of its 1st..3rd previous calls."""
    sections = sections.sort_values(["symbol", "call_time", "date"])
    by_symbol = sections.groupby("symbol")["transcript_row"]
    for k in range(1, WINDOW):
        sections[f"previous_{k}"] = by_symbol.shift(k)
    return sections.set_index("transcript_row")


def net_tone(frame, section):
    return frame[f"{section}_mean_positive"] - frame[f"{section}_mean_negative"]


def main():
    labels = pd.read_parquet(
        LABELS_PATH,
        columns=["event_id", "transcript_row", "symbol", "call_time_used_et", "label"],
    )
    labels["call_date"] = to_et_date(labels["call_time_used_et"])
    labels["split"] = labels["call_date"].dt.year.map(split_name)

    calls = load_calls().set_index("transcript_row")
    previous = previous_rows(call_times())
    for k in range(1, WINDOW):
        labels[f"previous_{k}"] = labels["transcript_row"].map(
            previous[f"previous_{k}"]
        )

    # Current-call table.
    current = calls.loc[labels["transcript_row"]]
    data = labels[["event_id", "transcript_row", "symbol", "call_date", "split", "label"]]
    data = data.assign(
        **{c: current[c].to_numpy() for c in INPUTS},
        eps_surprise_missing=current["eps_surprise_missing"].to_numpy(),
    )

    # Tone change: average of the prepared-remarks and management-answers
    # net-tone changes versus the previous call. 0 when there is none.
    has_previous = labels["previous_1"].notna()
    data["has_previous_call"] = has_previous.to_numpy()
    tone_change = np.zeros(len(data))
    prev = calls.loc[labels.loc[has_previous, "previous_1"].astype(int)]
    now = current[has_previous.to_numpy()]
    tone_change[has_previous.to_numpy()] = np.mean([
        net_tone(now, s).to_numpy() - net_tone(prev, s).to_numpy()
        for s in ["prepared_remarks", "management_answers"]
    ], axis=0)
    data["tone_change"] = tone_change

    # GRU windows, oldest call first. Missing previous calls are zero rows
    # with mask 0 at the oldest steps.
    X = np.zeros((len(data), WINDOW, len(INPUTS)), dtype=np.float32)
    mask = np.zeros((len(data), WINDOW), dtype=np.float32)
    X[:, -1] = data[INPUTS].to_numpy()
    mask[:, -1] = 1
    for k in range(1, WINDOW):
        rows = labels[f"previous_{k}"]
        found = rows.notna().to_numpy()
        missing = set(rows[found].astype(int)) - set(calls.index)
        assert not missing, f"previous calls without FinBERT scores: {missing}"
        X[found, -1 - k] = calls.loc[rows[found].astype(int), INPUTS].to_numpy()
        mask[found, -1 - k] = 1
        # No look-ahead: every previous call is dated before the event's call.
        earlier = previous.loc[rows[found].astype(int), "call_time"].to_numpy()
        now = previous.loc[labels.loc[found, "transcript_row"], "call_time"].to_numpy()
        assert (earlier < now).all()

    # Checks.
    assert data["event_id"].is_unique
    assert not data[INPUTS + ["tone_change"]].isna().any().any()
    assert not np.isnan(X).any()
    assert (X[mask == 0] == 0).all()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUTPUT_DIR / "model_inputs.parquet", index=False)
    y = (data["label"] == "UP").astype(np.int8).to_numpy()
    for split in SPLITS:
        keep = (data["split"] == split).to_numpy()
        np.savez(
            OUTPUT_DIR / f"windows_{split}.npz",
            X=X[keep],
            mask=mask[keep],
            y=y[keep],
            event_id=data.loc[keep, "event_id"].to_numpy(dtype=str),
            feature_names=np.array(INPUTS),
        )

    # Summary.
    previous_calls = mask.sum(axis=1) - 1
    summary = pd.DataFrame({
        "events": data.groupby("split").size(),
        "UP": data.loc[data["label"] == "UP"].groupby("split").size(),
        "padded_windows": pd.Series(previous_calls < WINDOW - 1).groupby(data["split"]).sum(),
        "no_previous_call": (~data["has_previous_call"]).groupby(data["split"]).sum(),
        "eps_missing": data.groupby("split")["eps_surprise_missing"].sum(),
    }).reindex(SPLITS)
    summary["DOWN"] = summary["events"] - summary["UP"]
    print(summary.to_string())
    print("\nPrevious calls in window (eligible events):")
    print(pd.Series(previous_calls.astype(int)).value_counts().sort_index().to_string())

    window_rows = pd.Series(labels[[f"previous_{k}" for k in range(1, WINDOW)]]
                            .stack().astype(int).unique())
    window_calls = calls.loc[window_rows[~window_rows.isin(labels["transcript_row"])]]
    print(
        f"\nPrevious calls that are not eligible events: {len(window_calls):,}; "
        f"EPS surprise missing for {window_calls['eps_surprise_missing'].mean():.1%}"
    )
    print("Their EPS match status:")
    print(window_calls["eps_match_status"].value_counts().to_string())
    print(
        "\nTone change (train): mean "
        f"{data.loc[data['split'] == 'train', 'tone_change'].mean():.3f}, std "
        f"{data.loc[data['split'] == 'train', 'tone_change'].std():.3f}"
    )
    print(f"\nSaved model_inputs.parquet and windows_*.npz to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
