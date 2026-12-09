"""Aggregate saved Avaaz run metrics into CSV and LaTeX tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
OUTPUT_DIR = ROOT / "report" / "tables"
METRICS = ("accuracy", "macro_f1", "ece")
CSV_COLUMNS = (
    "model",
    "seeds",
    "accuracy_mean",
    "accuracy_std",
    "macro_f1_mean",
    "macro_f1_std",
    "ece_mean",
    "ece_std",
)
SEED_SUFFIX = re.compile(r"_s\d+$")


def _model_name(run_name):
    return SEED_SUFFIX.sub("", run_name)


def _metric_value(payload, split, metric, path):
    try:
        value = float(payload[split][metric])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} is missing numeric {split}.{metric}") from error
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{path} has invalid {split}.{metric}: {value}")
    return value


def _format_latex(value):
    if value is None:
        return "--"
    return f"{value:.3f}"


def _latex_model_name(name):
    return name.replace("_", r"\_")


def aggregate_runs(runs_dir=RUNS_DIR, output_dir=OUTPUT_DIR, *, split="val"):
    """Group run metrics by model and write mean/sample-std tables.

    A trailing ``_s<number>`` is treated as a seed suffix. The sample standard
    deviation uses ``ddof=1``; with one run, its standard deviation is undefined
    and the corresponding CSV cell is left blank.
    """
    if split not in {"val", "test"}:
        raise ValueError("split must be 'val' or 'test'")

    runs_dir = Path(runs_dir)
    output_dir = Path(output_dir)
    metrics_files = sorted(runs_dir.glob("*/metrics.json"))
    groups = defaultdict(lambda: {metric: [] for metric in METRICS})

    for path in metrics_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read metrics file {path}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path} must contain a JSON object")
        # A run without predictions for this split is not included. This allows
        # aggregating test results before every model has had its one test run.
        if split not in payload:
            continue

        model = _model_name(path.parent.name)
        for metric in METRICS:
            groups[model][metric].append(_metric_value(payload, split, metric, path))

    if not groups:
        raise ValueError(f"No runs with {split!r} metrics found under {runs_dir}")

    rows = []
    for model in sorted(groups):
        row = {"model": model, "seeds": len(groups[model][METRICS[0]])}
        for metric in METRICS:
            values = groups[model][metric]
            row[f"{metric}_mean"] = sum(values) / len(values)
            row[f"{metric}_std"] = (
                math.sqrt(sum((value - row[f"{metric}_mean"]) ** 2 for value in values) / (len(values) - 1))
                if len(values) > 1
                else None
            )
        rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    tex_path = output_dir / "results.tex"
    with tex_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("% Split: " + split + "\n")
        stream.write("\\begin{tabular}{lrrrr}\n")
        stream.write("\\hline\n")
        stream.write("Model & Seeds & Accuracy & Macro-F1 & ECE \\\\\n")
        stream.write("\\hline\n")
        for row in rows:
            cells = []
            for metric in METRICS:
                mean = _format_latex(row[f"{metric}_mean"])
                std = _format_latex(row[f"{metric}_std"])
                cells.append(rf"${mean} \pm {std}$" if std != "--" else rf"${mean}$")
            stream.write(
                f"{_latex_model_name(row['model'])} & {row['seeds']} & "
                + " & ".join(cells)
                + " \\\\\n"
            )
        stream.write("\\hline\n\\end{tabular}\n")

    return csv_path, tex_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="Directory containing run subdirectories")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for results.csv and results.tex")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="Metrics split to aggregate")
    args = parser.parse_args(argv)
    try:
        csv_path, tex_path = aggregate_runs(args.runs_dir, args.output_dir, split=args.split)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {csv_path} and {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
