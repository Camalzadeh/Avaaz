"""Plot row-normalized confusion matrices and compare confusable letter pairs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from avaaz.labels import CONFUSABLE_PAIRS, LABEL_ID, LETTERS, NUM_CLASSES
from avaaz.paths import ROOT


def read_metrics(run, split):
    path = run / "metrics.json"
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))[split]
        confusion = metrics["confusion_matrix"]
        letters = confusion["letters"]
        counts = np.asarray(confusion["counts"], dtype=float)
        if (
            len(letters) != NUM_CLASSES or set(letters) != set(LETTERS)
            or counts.shape != (NUM_CLASSES, NUM_CLASSES)
            or not np.isfinite(counts).all() or (counts < 0).any()
            or not np.equal(counts, np.floor(counts)).all()
        ):
            raise ValueError("expected a 32×32 matrix of non-negative integer counts")
        order = [letters.index(letter) for letter in LETTERS]
        counts = counts[np.ix_(order, order)].astype(np.int64)
        f1 = {
            letter: float(metrics["per_class"][letter]["f1"])
            for pair in CONFUSABLE_PAIRS for letter in pair
        }
        if not all(0 <= value <= 1 for value in f1.values()):
            raise ValueError("F1 scores must be between 0 and 1")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} [{split}]: {error}") from error
    return counts, f1


def normalize_rows(counts):
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros(counts.shape, dtype=float), where=totals > 0)


def plot_confusion(counts, name, split, destination):
    figure = Figure(figsize=(10, 9), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.set_facecolor("#eeeeee")
    values = np.ma.array(
        normalize_rows(counts),
        mask=np.broadcast_to(counts.sum(axis=1, keepdims=True) == 0, counts.shape),
    )
    heatmap = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
    ax.set_xticks(range(NUM_CLASSES), LETTERS, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), LETTERS)
    ax.set(xlabel="Predicted letter", ylabel="True letter", title=f"{name} · {split}")
    figure.colorbar(heatmap, ax=ax, format=PercentFormatter(1), label="Share of true class")
    figure.savefig(destination, dpi=160)


def analyze_runs(runs, *, split="val", figures_dir, tables_dir):
    runs = [Path(run) for run in runs]
    names = [run.name for run in runs]
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide at least one run, with a unique directory name for each run")
    results = [read_metrics(run, split) for run in runs]

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, (counts, _) in zip(names, results, strict=True):
        plot_confusion(counts, name, split, figures_dir / f"confusion_{name}.png")

    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    table = tables_dir / "confusable_pairs.csv"
    with table.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        measures = ("X_as_Y", "Y_as_X", "X_f1", "Y_f1")
        writer.writerow(["split", "X", "Y", *(f"{name}.{key}" for name in names for key in measures)])
        for left, right in CONFUSABLE_PAIRS:
            x, y = LABEL_ID[left], LABEL_ID[right]
            writer.writerow([
                split, left, right,
                *(value for counts, f1 in results for value in
                  (counts[x, y], counts[y, x], f1[left], f1[right])),
            ])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, metavar="RUN")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "report/figures")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "report/tables")
    args = parser.parse_args()
    try:
        table = analyze_runs(
            args.runs, split=args.split, figures_dir=args.figures_dir, tables_dir=args.tables_dir,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {len(args.runs)} confusion plots and {table}")


if __name__ == "__main__":
    main()
