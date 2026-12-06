"""Create the test-accuracy comparison figure from curated project results.

Run from the repository root:
    python figures/plot_test_accuracy_baselines_models.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "model_tuning"
OUTPUT_PATH = Path(__file__).resolve().with_name("test_accuracy_baselines_models.png")

# Single reported test-set scores from the current-results table in EXPERIMENTS.md.
BASELINES = (
    ("B0", "Random", 49.0),
    ("B1", "EPS-surprise rule", 57.0),
    ("B2", "Tone-change rule", 55.2),
    ("B3", "Logistic regression", 59.0),
)
MODEL_NAMES = {
    "A": "Feedforward",
    "B": "Feedforward + tone change",
    "C": "GRU",
}
MODEL_COLORS = {
    "A": "#2f6b9a",
    "B": "#23827b",
    "C": "#7656a5",
}


def main():
    with (RESULTS_DIR / "test_summary.csv").open(
        newline="", encoding="utf-8"
    ) as result_file:
        test_summary = {
            row["model"]: row for row in csv.DictReader(result_file)
        }

    rows = [
        (f"{code}  {name}", accuracy, None, "#7b8794")
        for code, name, accuracy in BASELINES
    ]
    for model in ("A", "B", "C"):
        result = test_summary[model]
        rows.append(
            (
                f"{model}  {MODEL_NAMES[model]}",
                float(result["mean_test_accuracy"]) * 100,
                float(result["std_test_accuracy"]) * 100,
                MODEL_COLORS[model],
            )
        )

    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    y_positions = list(range(len(rows) - 1, -1, -1))
    for y, (_label, accuracy, standard_deviation, color) in zip(y_positions, rows):
        ax.errorbar(
            accuracy,
            y,
            xerr=standard_deviation,
            fmt="o",
            color=color,
            markersize=7,
            capsize=4,
            elinewidth=1.6,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=3,
        )
        value = (
            f"{accuracy:.1f}%"
            if standard_deviation is None
            else f"{accuracy:.1f} ± {standard_deviation:.1f}%"
        )
        ax.annotate(
            value,
            (accuracy + (standard_deviation or 0) + 0.2, y),
            va="center",
            fontsize=9,
            color="#30343b",
        )

    ax.axvline(50, color="#676d75", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(
        50.15,
        5.5,
        "50% reference",
        color="#676d75",
        fontsize=8.5,
        va="center",
        ha="left",
    )
    ax.set_yticks(y_positions, [row[0] for row in rows])
    ax.set_xlim(45, 68)
    ax.set_xticks(range(46, 67, 2))
    ax.set_xlabel("Test-set directional accuracy (%)")
    ax.grid(axis="x", color="#e5e5e0", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)

    fig.suptitle(
        "Test accuracy: baselines and neural models",
        x=0.30,
        y=0.98,
        ha="left",
        fontsize=13,
    )
    fig.text(
        0.30,
        0.925,
        "2024–2025 test set (2,020 events). A/B/C: mean ± sample SD across "
        "five seeds; baselines: single reported scores.",
        ha="left",
        va="center",
        fontsize=9,
        color="#555b63",
    )
    fig.subplots_adjust(left=0.30, right=0.93, top=0.86, bottom=0.14)
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
