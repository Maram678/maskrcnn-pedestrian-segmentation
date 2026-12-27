"""Draw the README figures from the result files under results/.

python scripts/plot_results.py

Only matplotlib and the JSON files in results/ are needed; nothing is retrained.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

# Fixed colour per setup, so a setup has the same colour in every figure.
COLOURS = {
    "default_seed42": "#257de0",
    "original_setup_seed42": "#f47230",
    "coco_person_seed42": "#666666",
    "improved_seed42": "#00b894",
}
LABELS = {
    "coco_person_seed42": "COCO model, person class,\nno fine-tuning",
    "original_setup_seed42": "Original setup\n(ImageNet backbone only)",
    "default_seed42": "Default config\n(COCO weights)",
    "improved_seed42": "Improved recipe",
}
TEXT = "#191919"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def available(names, filename):
    return [name for name in names if (RESULTS / name / filename).is_file()]


def plot_validation_curves():
    runs = available(["default_seed42", "original_setup_seed42", "improved_seed42"], "history.json")
    baseline = load("coco_person_seed42/val_metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, kind, title in zip(axes, ("box", "mask"), ("Boxes", "Masks")):
        for name in runs:
            history = load(f"{name}/history.json")
            axis.plot(
                [row["epoch"] for row in history],
                [row[f"val_{kind}_map"] for row in history],
                color=COLOURS[name],
                linewidth=2,
                marker="o",
                markersize=4,
                label=LABELS[name].replace("\n", " "),
            )
        axis.axhline(
            baseline[f"{kind}_map"],
            color=COLOURS["coco_person_seed42"],
            linestyle="--",
            linewidth=1.5,
            label=LABELS["coco_person_seed42"].replace("\n", " "),
        )
        axis.set_title(f"{title}: validation mAP (IoU 0.50:0.95)", color=TEXT)
        axis.set_xlabel("Epoch")
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("mAP on the 25 validation images")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ASSETS / "validation_map_per_epoch.png", dpi=110)
    plt.close(fig)


def plot_test_comparison():
    setups = available(
        ["coco_person_seed42", "original_setup_seed42", "default_seed42", "improved_seed42"],
        "test_metrics.json",
    )
    metrics = {name: load(f"{name}/test_metrics.json") for name in setups}
    fig, axis = plt.subplots(figsize=(9, 4))
    width = 0.38
    for offset, kind, colour in ((-width / 2, "box", "#257de0"), (width / 2, "mask", "#f47230")):
        positions = [index + offset for index in range(len(setups))]
        values = [metrics[name][f"{kind}_map"] for name in setups]
        bars = axis.bar(positions, values, width - 0.04, color=colour, label=f"{kind} mAP")
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.01,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=TEXT,
            )
    axis.set_xticks(range(len(setups)), [LABELS[name] for name in setups], fontsize=9)
    axis.set_ylim(0, 1)
    axis.set_ylabel("mAP (IoU 0.50:0.95)")
    axis.set_title("Test split, seed 42 (25 images): box and mask mAP by setup", color=TEXT)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ASSETS / "test_map_by_setup.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    plot_validation_curves()
    plot_test_comparison()
    print("Figures written to", ASSETS)
