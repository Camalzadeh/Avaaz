"""Late fusion of two model families: average the class probabilities of paired seeds on shared samples."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avaaz.evaluation import PROBABILITY_COLUMNS, macro_f1_for_present_classes  # noqa: E402

DEFAULT_PAIRS = (
    "landmark_gru:rgb_resnet18",
    "landmark_gru_big:rgb_resnet18",
    "landmark_gru_big_no_ls:rgb_resnet18",
    "landmark_gru:rgb_resnet18_kaggle",
    "landmark_gru_big:rgb_resnet18_kaggle",
)
SCORES = ("a_macro_f1", "b_macro_f1", "ensemble_macro_f1", "a_accuracy", "b_accuracy", "ensemble_accuracy")


def _read_split(run, split):
    rows = pd.read_csv(Path(run) / "preds.csv", dtype={"sample_id": str, "split": str})
    return rows[rows["split"] == split].set_index("sample_id")


def ensemble_scores(run_a, run_b, split="val"):
    """Score both runs and their probability average on the samples both runs predicted."""
    first = _read_split(run_a, split)
    second = _read_split(run_b, split)
    common = first.index.intersection(second.index).sort_values()
    if common.empty:
        raise ValueError(f"{run_a} and {run_b} share no {split} samples")
    labels = first.loc[common, "label"].to_numpy(dtype=int)
    if not np.array_equal(labels, second.loc[common, "label"].to_numpy(dtype=int)):
        raise ValueError(f"{run_a} and {run_b} disagree on labels")

    probabilities = {
        "a": first.loc[common, PROBABILITY_COLUMNS].to_numpy(dtype=float),
        "b": second.loc[common, PROBABILITY_COLUMNS].to_numpy(dtype=float),
    }
    probabilities["ensemble"] = (probabilities["a"] + probabilities["b"]) / 2
    scores = {"samples": len(common)}
    for name, values in probabilities.items():
        predictions = values.argmax(axis=1)
        scores[f"{name}_macro_f1"] = macro_f1_for_present_classes(labels, predictions)
        scores[f"{name}_accuracy"] = float((predictions == labels).mean())
    return scores


def ensemble_pairs(runs_dir, pairs=DEFAULT_PAIRS, seeds=(0, 1, 2), split="val"):
    """Pair <a>_s<seed> with <b>_s<seed> for every pair and seed that has predictions."""
    rows = []
    for pair in pairs:
        first, second = pair.split(":")
        for seed in seeds:
            run_a = Path(runs_dir) / f"{first}_s{seed}"
            run_b = Path(runs_dir) / f"{second}_s{seed}"
            if not (run_a / "preds.csv").is_file() or not (run_b / "preds.csv").is_file():
                continue
            rows.append({"pair": pair, "seed": seed, **ensemble_scores(run_a, run_b, split)})
    if not rows:
        raise ValueError(f"No run pairs with predictions under {runs_dir}")
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--pairs", nargs="+", default=list(DEFAULT_PAIRS), metavar="A:B")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, help="CSV path (default: report/tables/ensemble_<split>.csv)")
    args = parser.parse_args(argv)
    output = args.output or ROOT / "report" / "tables" / f"ensemble_{args.split}.csv"
    try:
        table = ensemble_pairs(args.runs_dir, args.pairs, args.seeds, args.split)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    summary = table.groupby("pair")[list(SCORES)].agg(["mean", "std"]).round(4)
    print(summary.to_string())
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
