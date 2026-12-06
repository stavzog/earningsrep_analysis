"""Derive per-seed confusion counts from the saved aggregate test metrics.

This script does not load model inputs or run inference.

Run from the repository root:
    python scripts/summarize_test_confusion.py
"""

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "model_tuning"
INPUT_RESULTS = RESULTS_DIR / "test_results.csv"
INPUT_INFO = RESULTS_DIR / "test_run_info.json"
OUTPUT_PATH = RESULTS_DIR / "test_confusion_by_seed.csv"
# The saved predicted-UP fraction is a float32 tensor mean, so its reverse
# conversion to an event count can differ slightly from an integer.
COUNT_TOLERANCE = 0.001


def _recover_count(fraction, total, field_name):
    """Convert a saved metric fraction back to its integer event count."""
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError(f"{field_name} must be a finite fraction between 0 and 1")

    scaled = fraction * total
    nearest = round(scaled)
    if abs(scaled - nearest) > COUNT_TOLERANCE:
        raise ValueError(
            f"{field_name} does not correspond to an integer count "
            f"for {total} events"
        )
    return int(nearest)


def confusion_counts(test_accuracy, test_predicted_up, test_events, test_up):
    """Reconstruct TN, FP, FN and TP from accuracy, predicted-UP rate and class counts."""
    if test_events <= 0:
        raise ValueError("test_events must be positive")
    if not 0 <= test_up <= test_events:
        raise ValueError("test_up must be between zero and test_events")

    test_down = test_events - test_up
    correct = _recover_count(test_accuracy, test_events, "test_accuracy")
    predicted_up = _recover_count(
        test_predicted_up, test_events, "test_predicted_up"
    )

    # correct = TP + TN and predicted_up = TP + FP, with TN + FP = test_down.
    tp_numerator = correct - test_down + predicted_up
    if tp_numerator % 2:
        raise ValueError("Saved metrics do not imply integer confusion counts")

    tp = tp_numerator // 2
    fp = predicted_up - tp
    fn = test_up - tp
    tn = test_down - fp
    counts = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    if any(count < 0 for count in counts.values()):
        raise ValueError("Saved metrics imply negative confusion counts")
    if tn + fp != test_down or fn + tp != test_up:
        raise ValueError("Confusion counts do not match the actual class counts")
    if tn + tp != correct or tp + fp != predicted_up:
        raise ValueError("Confusion counts do not match the saved metrics")
    return counts


def make_rows(result_rows, test_events, test_up):
    """Add per-seed confusion counts and class recall to saved model metrics."""
    rows = []
    seen = set()
    test_down = test_events - test_up
    for result in result_rows:
        model = result["model"]
        seed = int(result["seed"])
        key = (model, seed)
        if key in seen:
            raise ValueError(f"Duplicate test result for model {model}, seed {seed}")
        seen.add(key)

        counts = confusion_counts(
            result["test_accuracy"],
            result["test_predicted_up"],
            test_events,
            test_up,
        )
        rows.append({
            "model": model,
            "seed": seed,
            "test_events": test_events,
            "actual_up": test_up,
            "actual_down": test_down,
            **counts,
            "up_recall": round(counts["tp"] / test_up, 6) if test_up else "",
            "down_recall": (
                round(counts["tn"] / test_down, 6) if test_down else ""
            ),
        })

    if not rows:
        raise ValueError("No per-seed test results were found")
    return sorted(rows, key=lambda row: (row["model"], row["seed"]))


def main():
    with INPUT_RESULTS.open(newline="", encoding="utf-8") as result_file:
        result_rows = list(csv.DictReader(result_file))
    with INPUT_INFO.open(encoding="utf-8") as info_file:
        test_info = json.load(info_file)

    rows = make_rows(
        result_rows,
        int(test_info["test_events"]),
        int(test_info["test_up"]),
    )
    fieldnames = [
        "model",
        "seed",
        "test_events",
        "actual_up",
        "actual_down",
        "tn",
        "fp",
        "fn",
        "tp",
        "up_recall",
        "down_recall",
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} per-seed confusion matrices to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
