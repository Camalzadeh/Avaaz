"""Evaluate the predictions saved by Avaaz's training pipeline."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from avaaz.labels import CONFUSABLE_PAIRS, DYNAMIC, LABEL_ID, LETTERS, NUM_CLASSES, STATIC

PROBABILITY_COLUMNS = [f"prob_{index:02d}" for index in range(NUM_CLASSES)]
SPLITS = ("val", "test")


def _calibration(labels, predictions, probabilities, bins=15):
    confidence = probabilities.max(axis=1)
    correct = predictions == labels
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    breakdown = []
    error = 0.0
    for index in range(bins):
        members = bin_ids == index
        count = int(members.sum())
        accuracy = float(correct[members].mean()) if count else None
        mean_confidence = float(confidence[members].mean()) if count else None
        if count:
            error += count / len(labels) * abs(accuracy - mean_confidence)
        breakdown.append({
            "lower": index / bins,
            "upper": (index + 1) / bins,
            "count": count,
            "accuracy": accuracy,
            "confidence": mean_confidence,
        })
    return error, breakdown


def macro_f1_for_present_classes(labels, predictions):
    """Average F1 across classes with at least one ground-truth sample."""
    return float(f1_score(labels, predictions, labels=np.unique(labels), average="macro", zero_division=0))


def _metrics_by_kind(labels, predictions):
    results = {}
    for kind, letters in (("static", STATIC), ("dynamic", DYNAMIC)):
        selected = np.isin(labels, [LABEL_ID[letter] for letter in letters])
        actual = labels[selected]
        predicted = predictions[selected]
        results[kind] = {
            "accuracy": float(np.mean(actual == predicted)) if len(actual) else None,
            "macro_f1": macro_f1_for_present_classes(actual, predicted) if len(actual) else None,
            "support": len(actual),
        }
    return results


def classification_metrics(labels, predictions, probabilities):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    matrix = confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))
    scores = f1_score(labels, predictions, labels=range(NUM_CLASSES), average=None, zero_division=0)
    support = matrix.sum(axis=1)
    present = support > 0
    # Stable sort breaks probability ties by ascending class ID.
    top5 = np.argsort(-probabilities, axis=1, kind="stable")[:, :5]
    ece, calibration_bins = _calibration(labels, predictions, probabilities)
    return {
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(scores[present].mean()),
        "classes_evaluated": int(present.sum()),
        "top5_accuracy": float(np.mean(np.any(top5 == labels[:, None], axis=1))),
        "by_kind": _metrics_by_kind(labels, predictions),
        "per_class": {
            letter: {"f1": float(scores[index]), "support": int(support[index])}
            for index, letter in enumerate(LETTERS)
        },
        "pairs": {
            f"{left}/{right}": {
                f"{left}_as_{right}": int(matrix[LABEL_ID[left], LABEL_ID[right]]),
                f"{right}_as_{left}": int(matrix[LABEL_ID[right], LABEL_ID[left]]),
            }
            for left, right in CONFUSABLE_PAIRS
        },
        "ece": ece,
        "confusion_matrix": {"letters": list(LETTERS), "counts": matrix.tolist()},
        "calibration_bins": calibration_bins,
    }


def _read_predictions(path):
    rows = pd.read_csv(path, dtype={"sample_id": str, "split": str})
    required = {"sample_id", "split", "label", "pred", *PROBABILITY_COLUMNS}
    if missing := required - set(rows.columns):
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if rows.empty or rows["sample_id"].fillna("").str.strip().eq("").any():
        raise ValueError("Predictions must contain rows with nonempty sample IDs")
    if not rows["split"].isin(SPLITS).all() or rows.duplicated(["split", "sample_id"]).any():
        raise ValueError("Expected unique sample IDs per val/test split")

    for column in ("label", "pred"):
        values = pd.to_numeric(rows[column], errors="coerce").to_numpy(dtype=float)
        if not (np.isfinite(values) & (values >= 0) & (values < NUM_CLASSES) & (values % 1 == 0)).all():
            raise ValueError(f"{column} must contain integer class IDs from 0 to {NUM_CLASSES - 1}")
        rows[column] = values.astype(int)

    probabilities = rows[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be finite and within [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Class probabilities must sum to 1 for every sample")
    if not np.allclose(probabilities[np.arange(len(rows)), rows["pred"]], probabilities.max(axis=1)):
        raise ValueError("Predicted class must have the highest probability")
    return rows


def _metrics_for_rows(rows):
    return classification_metrics(rows["label"], rows["pred"], rows[PROBABILITY_COLUMNS])


def evaluate_run(run):
    """Recalculate metrics and preserve training metadata for evaluated splits."""
    run = Path(run)
    rows = _read_predictions(run / "preds.csv")
    output = run / "metrics.json"
    previous = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    if not isinstance(previous, dict):
        raise ValueError("metrics.json must contain a JSON object")
    sources = rows["sample_id"].str.split("-", n=1).str[0]
    rows = rows.assign(source=sources.where(sources.isin({"kaggle", "azslfs", "azsld"}), "unknown"))

    results = {}
    for split, split_rows in rows.groupby("split", sort=False):
        metrics = _metrics_for_rows(split_rows)
        metrics["by_source"] = {
            source: _metrics_for_rows(source_rows)
            for source, source_rows in split_rows.groupby("source")
            if source != "unknown"
        }
        saved = previous.get(split, {})
        results[split] = {**{key: saved[key] for key in ("loss", "seed", "best_epoch") if key in saved}, **metrics}

    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Run directory containing preds.csv")
    args = parser.parse_args(argv)
    try:
        output = evaluate_run(args.run)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote evaluation metrics to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
