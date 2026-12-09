import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "24_aggregate.py"


def _write_run(runs_dir, name, *, val_macro_f1, test_macro_f1=None):
    metrics = {
        "val": {
            "accuracy": val_macro_f1,
            "macro_f1": val_macro_f1,
            "ece": 1 - val_macro_f1,
        }
    }
    if test_macro_f1 is not None:
        metrics["test"] = {
            "accuracy": test_macro_f1,
            "macro_f1": test_macro_f1,
            "ece": 1 - test_macro_f1,
        }
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_aggregate_groups_seed_runs_and_writes_mean_sample_std(tmp_path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "report" / "tables"
    runs_dir.mkdir()
    for seed, score in enumerate((0.8, 0.9, 1.0)):
        _write_run(runs_dir, f"landmark_gru_s{seed}", val_macro_f1=score)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-dir", str(runs_dir), "--output-dir", str(output_dir)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    with (output_dir / "results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "landmark_gru"
    assert row["seeds"] == "3"
    assert float(row["macro_f1_mean"]) == pytest.approx(0.9)
    assert float(row["macro_f1_std"]) == pytest.approx(0.1)
    assert float(row["accuracy_mean"]) == pytest.approx(0.9)
    assert float(row["ece_mean"]) == pytest.approx(0.1)

    latex = (output_dir / "results.tex").read_text(encoding="utf-8")
    assert r"landmark\_gru & 3" in latex
    assert r"$0.900 \pm 0.100$" in latex


def test_aggregate_can_select_test_split_and_uses_split_default(tmp_path):
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "out"
    runs_dir.mkdir()
    _write_run(runs_dir, "landmark_gru_s0", val_macro_f1=0.8, test_macro_f1=0.6)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--runs-dir",
            str(runs_dir),
            "--output-dir",
            str(output_dir),
            "--split",
            "test",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    with (output_dir / "results.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["macro_f1_mean"] == "0.6"
    assert row["macro_f1_std"] == ""
