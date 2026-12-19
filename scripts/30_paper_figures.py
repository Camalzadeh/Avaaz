"""Draw the two report figures from tracked runs: confusable-pair errors and the AzSLD curve."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from avaaz.labels import CONFUSABLE_PAIRS, LETTERS
from avaaz.paths import ROOT


SEEDS = (0, 1, 2)
PAIR_LETTERS = tuple(letter for pair in CONFUSABLE_PAIRS for letter in pair)
PAIR_MODELS = (("landmark_gru", "GRU"), ("rgb_resnet18_kaggle", "ResNet18"))
CURVE_SHARES = ((0, "landmark_gru"), (10, "landmark_gru_azsld10"), (25, "landmark_gru_azsld25"),
                (50, "landmark_gru_azsld50"), (100, "landmark_gru_azsld100"))
BLUE, GREY, ORANGE, INK = "#2F6FD0", "#6B7280", "#E8692E", "#1F2937"


def style():
    rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
        "pdf.fonttype": 42,
    })


def read_split(runs, name, split):
    path = Path(runs) / name / "metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))[split]
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"{path} [{split}]: {error}") from error


def summed_confusion(runs, model, split):
    total = np.zeros((len(LETTERS), len(LETTERS)), dtype=np.int64)
    for seed in SEEDS:
        confusion = read_split(runs, f"{model}_s{seed}", split)["confusion_matrix"]
        letters, counts = confusion["letters"], np.asarray(confusion["counts"], dtype=np.int64)
        if sorted(letters) != sorted(LETTERS) or counts.shape != total.shape:
            raise ValueError(f"{model}_s{seed}: expected a 32x32 confusion matrix")
        order = [letters.index(letter) for letter in LETTERS]
        total += counts[np.ix_(order, order)]
    return total


def pair_block(counts):
    index = [LETTERS.index(letter) for letter in PAIR_LETTERS]
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    return counts[np.ix_(index, index)], shares[np.ix_(index, index)]


def plot_pairs(runs, split, destination):
    figure = Figure(figsize=(3.5, 2.05), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    ticks = range(len(PAIR_LETTERS))
    pair_cells = {(2 * i, 2 * i + 1) for i in range(len(CONFUSABLE_PAIRS))}
    pair_cells |= {(col, row) for row, col in pair_cells}
    for ax, (model, label) in zip(axes, PAIR_MODELS, strict=True):
        counts, shares = pair_block(summed_confusion(runs, model, split))
        ax.imshow(shares, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        for row in ticks:
            for col in ticks:
                value = int(counts[row, col])
                if value == 0 and row != col:
                    continue
                dark = shares[row, col] > 0.55
                ax.text(col, row, str(value), ha="center", va="center", fontsize=6 if value > 99 else 7,
                        color="white" if dark else INK)
        for row, col in pair_cells:
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, lw=1.1,
                                   edgecolor=ORANGE if counts[row, col] else GREY))
        errors = sum(int(counts[row, col]) for row, col in pair_cells)
        ax.set_title(f"{label}: {errors} pair errors", pad=3)
        ax.set_xticks(ticks, PAIR_LETTERS)
        ax.set_yticks(ticks, PAIR_LETTERS)
        ax.tick_params(length=0, pad=1.5)
        ax.set_xlabel("Predicted letter", labelpad=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("True letter", labelpad=1.5)
    figure.savefig(destination)


def curve_points(runs, split):
    points = []
    for share, base in CURVE_SHARES:
        azsld = [read_split(runs, f"{base}_s{seed}_on_azsld", split)["macro_f1"] for seed in SEEDS]
        kaggle = [read_split(runs, f"{base}_s{seed}", split)["macro_f1"] for seed in SEEDS]
        points.append((share, statistics.mean(azsld), statistics.stdev(azsld),
                       statistics.mean(kaggle), statistics.stdev(kaggle)))
    return points


def plot_curve(runs, split, destination):
    points = curve_points(runs, split)
    shares = [point[0] for point in points]
    figure = Figure(figsize=(3.5, 1.9), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.errorbar(shares, [p[3] for p in points], yerr=[p[4] for p in points], color=GREY, lw=1.6,
                marker="s", ms=4, capsize=2, label="Kaggle validation")
    ax.errorbar(shares, [p[1] for p in points], yerr=[p[2] for p in points], color=BLUE, lw=1.6,
                marker="o", ms=4, capsize=2, label="AzSLD validation clips")
    for share, mean, offset in ((shares[0], points[0][1], (7, -1)), (shares[-1], points[-1][1], (0, -11))):
        ax.annotate(f"{mean:.3f}", (share, mean), textcoords="offset points", xytext=offset,
                    ha="left" if offset[0] else "center", va="center", fontsize=7, color=BLUE)
    ax.set_xticks(shares, [f"{share}%" for share in shares])
    ax.set_xlim(-5, 105)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Share of AzSLD training recordings added")
    ax.set_ylabel("Macro-F1")
    ax.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    figure.savefig(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "report/figures")
    parser.add_argument("--pairs-split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        plot_pairs(args.runs, args.pairs_split, args.out / "fig_pairs.pdf")
        plot_curve(args.runs, "val", args.out / "fig_azsld_curve.pdf")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {args.out / 'fig_pairs.pdf'} and {args.out / 'fig_azsld_curve.pdf'}")


if __name__ == "__main__":
    main()
