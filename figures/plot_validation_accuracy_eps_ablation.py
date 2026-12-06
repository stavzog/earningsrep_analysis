"""Create the validation-accuracy figure for the EPS-surprise ablation.

Run from the repository root:
    python figures/plot_validation_accuracy_eps_ablation.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "model_tuning"
OUTPUT_PATH = Path(__file__).resolve().with_name(
    "validation_accuracy_eps_ablation.png"
)
MODEL_NAMES = {
    "A": "Feedforward",
    "B": "Feedforward + tone change",
    "C": "GRU",
}


def matches_config(summary_row, selected_config):
    return (
        int(summary_row["hidden_size"]) == int(selected_config["hidden_size"])
        and float(summary_row["learning_rate"])
        == float(selected_config["learning_rate"])
        and float(summary_row["weight_decay"])
        == float(selected_config["weight_decay"])
    )


def get_model_comparison(model):
    model_dir = RESULTS_DIR / model
    selection = json.loads(
        (model_dir / "selection.json").read_text(encoding="utf-8")
    )
    winner = selection["winner"]

    with (model_dir / "rerun_summary.csv").open(
        newline="", encoding="utf-8"
    ) as result_file:
        reruns = list(csv.DictReader(result_file))
    full_features = next(
        row for row in reruns if matches_config(row, winner)
    )

    with (model_dir / "ablation_summary.csv").open(
        newline="", encoding="utf-8"
    ) as result_file:
        ablations = list(csv.DictReader(result_file))
    without_eps = next(
        row
        for row in ablations
        if row["model"] == "without eps_surprise_feature"
    )
    if not matches_config(without_eps, winner):
        raise ValueError(
            f"{model} ablation config does not match its selected config"
        )

    return {
        "full_mean": float(full_features["mean_validation_accuracy"]) * 100,
        "full_sd": float(full_features["std_validation_accuracy"]) * 100,
        "ablated_mean": float(without_eps["mean_validation_accuracy"]) * 100,
        "ablated_sd": float(without_eps["std_validation_accuracy"]) * 100,
    }


def main():
    comparisons = {
        model: get_model_comparison(model) for model in ("A", "B", "C")
    }
    y_positions = {"A": 2, "B": 1, "C": 0}
    full_color = "#2f6b9a"
    ablated_color = "#d17a35"

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    for model in ("A", "B", "C"):
        values = comparisons[model]
        y = y_positions[model]
        full_accuracy = values["full_mean"]
        ablated_accuracy = values["ablated_mean"]

        ax.plot(
            [ablated_accuracy, full_accuracy],
            [y, y],
            color="#a7adb4",
            linewidth=1.5,
            zorder=1,
        )
        ax.errorbar(
            full_accuracy,
            y,
            xerr=values["full_sd"],
            fmt="o",
            color=full_color,
            markersize=7,
            capsize=3,
            elinewidth=1.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label="With EPS surprise" if model == "A" else None,
            zorder=3,
        )
        ax.errorbar(
            ablated_accuracy,
            y,
            xerr=values["ablated_sd"],
            fmt="s",
            color=ablated_color,
            markersize=6.5,
            capsize=3,
            elinewidth=1.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label="Without EPS surprise" if model == "A" else None,
            zorder=3,
        )
        ax.annotate(
            f"{full_accuracy:.1f}%",
            (full_accuracy, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=full_color,
        )
        ax.annotate(
            f"{ablated_accuracy:.1f}%",
            (ablated_accuracy, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=ablated_color,
        )
        ax.text(
            64.6,
            y,
            f"−{full_accuracy - ablated_accuracy:.1f} pp",
            va="center",
            ha="left",
            fontsize=9,
            color="#30343b",
        )

    ax.text(
        64.6,
        2.55,
        "Decrease",
        va="bottom",
        ha="left",
        fontsize=8.5,
        color="#555b63",
    )
    ax.set_yticks(
        [2, 1, 0],
        [f"{model}  {MODEL_NAMES[model]}" for model in ("A", "B", "C")],
    )
    ax.set_ylim(-0.5, 2.95)
    ax.set_xlim(50, 67.5)
    ax.set_xticks(range(50, 67, 2))
    ax.set_xlabel("Validation directional accuracy (%)")
    ax.grid(axis="x", color="#e5e5e0", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.99),
        ncol=2,
        fontsize=9,
    )

    fig.suptitle(
        "Validation accuracy with and without EPS surprise",
        x=0.30,
        y=0.98,
        ha="left",
        fontsize=13,
    )
    fig.text(
        0.30,
        0.925,
        "2023 validation set (1,258 events); points show mean ± sample SD across "
        "five seeds. Difference is with EPS minus without EPS.",
        ha="left",
        va="center",
        fontsize=9,
        color="#555b63",
    )
    fig.subplots_adjust(left=0.30, right=0.93, top=0.86, bottom=0.15)
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
