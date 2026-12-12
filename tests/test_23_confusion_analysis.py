import csv
import json
from pathlib import Path
import runpy

import numpy as np

from avaaz.labels import CONFUSABLE_PAIRS, LABEL_ID, LETTERS, NUM_CLASSES


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/23_confusion_analysis.py"


def test_plots_and_pair_table_from_two_runs(tmp_path):
    script = runpy.run_path(str(SCRIPT))
    runs = []
    for name, errors in (("landmark_gru", 3), ("rgb_resnet18", 1)):
        run = tmp_path / name
        run.mkdir()
        runs.append(run)
        counts = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        c, cedilla = LABEL_ID["C"], LABEL_ID["Ç"]
        counts[c, c], counts[c, cedilla], counts[cedilla, c] = 7, errors, 2
        (run / "metrics.json").write_text(json.dumps({"val": {
            "confusion_matrix": {"letters": list(LETTERS), "counts": counts.tolist()},
            "per_class": {letter: {"f1": 0.7 if letter == "C" else 0.5} for letter in LETTERS},
        }}), encoding="utf-8")
    figures = tmp_path / "figures"
    table = script["analyze_runs"](runs, figures_dir=figures, tables_dir=tmp_path / "tables")
    for run in runs:
        assert (figures / f"confusion_{run.name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["X"], row["Y"]) for row in rows] == list(CONFUSABLE_PAIRS)
    assert rows[0]["landmark_gru.X_as_Y"] == "3"
    assert rows[0]["rgb_resnet18.X_as_Y"] == "1"
    assert rows[0]["landmark_gru.Y_as_X"] == "2"
    assert rows[0]["landmark_gru.X_f1"] == "0.7"
    assert rows[0]["rgb_resnet18.Y_f1"] == "0.5"


def test_normalize_rows_preserves_zero_support_rows():
    normalize = runpy.run_path(str(SCRIPT))["normalize_rows"]
    np.testing.assert_allclose(normalize(np.array([[3, 1], [0, 0]])), [[0.75, 0.25], [0, 0]])
