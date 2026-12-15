"""Tests for Task 29: late-fusion ensemble of two run families."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from avaaz.evaluation import PROBABILITY_COLUMNS
from avaaz.labels import NUM_CLASSES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "29_ensemble.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("ensemble_29", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_run(runs_dir, name, rows):
    run = runs_dir / name
    run.mkdir(parents=True)
    records = []
    for sample_id, split, label, probabilities in rows:
        vector = np.full(NUM_CLASSES, 0.0)
        for index, value in probabilities.items():
            vector[index] = value
        record = {"sample_id": sample_id, "split": split, "label": label, "pred": int(vector.argmax())}
        record.update(dict(zip(PROBABILITY_COLUMNS, vector)))
        records.append(record)
    pd.DataFrame(records).to_csv(run / "preds.csv", index=False)
    return run


def _complementary_runs(runs_dir, seed=0):
    gru = _write_run(runs_dir, f"gru_s{seed}", [
        ("k-1", "val", 0, {0: 0.9, 1: 0.1}),
        ("k-2", "val", 1, {0: 0.6, 1: 0.4}),
        ("k-3", "val", 2, {2: 0.8, 0: 0.2}),
        ("k-9", "test", 0, {0: 1.0}),
    ])
    rgb = _write_run(runs_dir, f"rgb_s{seed}", [
        ("k-1", "val", 0, {0: 0.4, 1: 0.6}),
        ("k-2", "val", 1, {1: 0.9, 0: 0.1}),
        ("k-3", "val", 2, {2: 0.7, 1: 0.3}),
        ("z-1", "val", 3, {3: 1.0}),
    ])
    return gru, rgb


def test_ensemble_scores_use_only_shared_samples_and_fix_disagreements(tmp_path):
    module = _load_script()
    gru, rgb = _complementary_runs(tmp_path)

    scores = module.ensemble_scores(gru, rgb, "val")

    assert scores["samples"] == 3
    assert scores["a_accuracy"] == pytest.approx(2 / 3)
    assert scores["b_accuracy"] == pytest.approx(2 / 3)
    assert scores["ensemble_accuracy"] == pytest.approx(1.0)
    assert scores["ensemble_macro_f1"] == pytest.approx(1.0)


def test_ensemble_scores_reject_label_mismatch(tmp_path):
    module = _load_script()
    first = _write_run(tmp_path, "a_s0", [("k-1", "val", 0, {0: 1.0})])
    second = _write_run(tmp_path, "b_s0", [("k-1", "val", 1, {1: 1.0})])

    with pytest.raises(ValueError, match="disagree"):
        module.ensemble_scores(first, second, "val")


def test_ensemble_scores_reject_runs_without_shared_samples(tmp_path):
    module = _load_script()
    first = _write_run(tmp_path, "a_s0", [("k-1", "val", 0, {0: 1.0})])
    second = _write_run(tmp_path, "b_s0", [("k-2", "val", 0, {0: 1.0})])

    with pytest.raises(ValueError, match="share no"):
        module.ensemble_scores(first, second, "val")


def test_ensemble_pairs_skip_missing_seeds(tmp_path):
    module = _load_script()
    _complementary_runs(tmp_path, seed=0)
    _write_run(tmp_path, "gru_s1", [("k-1", "val", 0, {0: 1.0})])

    table = module.ensemble_pairs(tmp_path, ["gru:rgb"], seeds=(0, 1, 2), split="val")

    assert table["seed"].tolist() == [0]
    assert table.loc[0, "pair"] == "gru:rgb"


def test_cli_writes_csv(tmp_path):
    _complementary_runs(tmp_path)
    output = tmp_path / "tables" / "ensemble_val.csv"

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-dir", str(tmp_path), "--pairs", "gru:rgb", "--seeds", "0",
         "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    table = pd.read_csv(output)
    assert table.loc[0, "ensemble_accuracy"] == pytest.approx(1.0)
    assert table.loc[0, "samples"] == 3


def test_cli_fails_without_pairs(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-dir", str(tmp_path), "--pairs", "gru:rgb"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "No run pairs" in result.stderr
