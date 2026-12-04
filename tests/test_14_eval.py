import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from avaaz.evaluation import PROBABILITY_COLUMNS, evaluate_run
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
    assert val["macro_f1"] == pytest.approx((2 / 3 + 2 / 3) / 32)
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
