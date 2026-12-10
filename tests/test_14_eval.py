import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from avaaz.evaluation import PROBABILITY_COLUMNS, classification_metrics, evaluate_run
from avaaz.labels import LABEL_ID

ROOT = Path(__file__).resolve().parents[1]


def _write_predictions(run, rows):
    with (run / "preds.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "split", "label", "pred", *PROBABILITY_COLUMNS])
        for sample, split, actual, predicted, confidence in rows:
            label, prediction = LABEL_ID[actual], LABEL_ID[predicted]
            probabilities = [(1 - confidence) / (len(PROBABILITY_COLUMNS) - 1)] * len(PROBABILITY_COLUMNS)
            probabilities[prediction] = confidence
            writer.writerow([sample, split, label, prediction, *probabilities])


def test_eval_cli_calculates_metrics_by_split_and_source(tmp_path):
    _write_predictions(tmp_path, [
        ("kaggle-02-1", "val", "C", "C", 0.8),
        ("kaggle-03-2", "val", "Ç", "C", 0.8),
        ("azslfs-03-3", "val", "Ç", "Ç", 0.6),
        ("azsld-1-example-00", "test", "C", "C", 1.0),
    ])
    output = tmp_path / "metrics.json"
    output.write_text(json.dumps({"val": {"best_epoch": 2, "seed": 42, "loss": 0.5}}))
    subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--run", str(tmp_path)],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    metrics = json.loads(output.read_text(encoding="utf-8"))
    val = metrics["val"]
    assert val["accuracy"] == pytest.approx(2 / 3)
    assert val["macro_f1"] == pytest.approx(2 / 3)
    assert val["classes_evaluated"] == 2
    assert val["per_class"]["Ç"] == {"f1": pytest.approx(2 / 3), "support": 2}
    assert val["ece"] == pytest.approx(1 / 3)
    assert val["pairs"]["C/Ç"] == {"C_as_Ç": 0, "Ç_as_C": 1}
    assert val["confusion_matrix"]["counts"][LABEL_ID["Ç"]][LABEL_ID["C"]] == 1
    assert sum(entry["count"] for entry in val["calibration_bins"]) == 3
    assert val["by_source"]["kaggle"]["accuracy"] == 0.5
    assert val["by_source"]["azslfs"]["accuracy"] == 1
    assert val["best_epoch"] == 2 and val["seed"] == 42 and val["loss"] == 0.5
    assert metrics["test"]["ece"] == 0
    assert metrics["test"]["by_source"]["azsld"]["accuracy"] == 1


def test_invalid_probabilities_leave_existing_metrics_intact(tmp_path):
    _write_predictions(tmp_path, [("kaggle-02-1", "val", "C", "C", 1.1)])
    output = tmp_path / "metrics.json"
    original = '{"val":{"accuracy":0.9}}'
    output.write_text(original)
    with pytest.raises(ValueError, match="Probabilities"):
        evaluate_run(tmp_path)
    assert output.read_text() == original


def test_perfect_predictions_average_only_the_four_present_classes():
    labels = [LABEL_ID[letter] for letter in ("A", "B", "C", "Ç")]
    probabilities = np.eye(len(PROBABILITY_COLUMNS))[labels]
    metrics = classification_metrics(labels, labels, probabilities)

    assert metrics["macro_f1"] == 1.0
    assert metrics["classes_evaluated"] == 4
    assert metrics["top5_accuracy"] == 1.0
    assert metrics["per_class"]["D"] == {"f1": 0.0, "support": 0}


def test_top_five_and_kind_metrics_count_missed_classes():
    a, b, cedilla = (LABEL_ID[letter] for letter in ("A", "B", "Ç"))
    labels = [a, b, cedilla, cedilla]
    predictions = [a, a, cedilla, a]
    probabilities = np.zeros((4, len(PROBABILITY_COLUMNS)))
    probabilities[0, a] = probabilities[2, cedilla] = 1
    probabilities[1, [a, 4, 5, 6, b]] = [0.4, 0.2, 0.18, 0.12, 0.1]
    probabilities[3, [a, 4, 5, 6, 7, cedilla]] = [0.35, 0.2, 0.16, 0.14, 0.1, 0.05]
    metrics = classification_metrics(labels, predictions, probabilities)

    assert metrics["macro_f1"] == pytest.approx((0.5 + 0 + 2 / 3) / 3)
    assert metrics["classes_evaluated"] == 3
    assert metrics["top5_accuracy"] == 0.75
    assert metrics["per_class"]["B"] == {"f1": 0.0, "support": 1}
    assert metrics["by_kind"]["static"] == {"accuracy": 0.5, "macro_f1": pytest.approx(1 / 3), "support": 2}
    assert metrics["by_kind"]["dynamic"] == {"accuracy": 0.5, "macro_f1": pytest.approx(2 / 3), "support": 2}
    static_only = classification_metrics(labels[:2], predictions[:2], probabilities[:2])
    assert static_only["by_kind"]["dynamic"] == {"accuracy": None, "macro_f1": None, "support": 0}
