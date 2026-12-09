import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from avaaz.labels import LABEL_ID
from avaaz.train import build_datasets, run_training

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def single_torch_thread():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def _mini_config(root):
    manifest = root / "manifest.csv"
    split_file = root / "splits.csv"
    landmarks_dir = root / "landmarks"
    landmarks_dir.mkdir(parents=True)

    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "source", "path", "letter", "label", "media"])
        writer.writeheader()
        for split in ("train", "val", "test"):
            for index, letter in enumerate(("A", "B", "Ç")):
                sample_id = f"kaggle-{split}-{index}"
                writer.writerow({
                    "sample_id": sample_id,
                    "source": "kaggle",
                    "path": f"{sample_id}.jpg",
                    "letter": letter,
                    "label": LABEL_ID[letter],
                    "media": "image",
                })
                rng = np.random.default_rng(index + len(split))
                xyz = rng.normal(size=(1, 2, 21, 3)).astype(np.float32)
                present = np.ones((1, 2), dtype=bool)
                score = np.ones((1, 2), dtype=np.float32)
                np.savez_compressed(
                    landmarks_dir / f"{sample_id}.npz",
                    xyz=xyz,
                    present=present,
                    score=score,
                    fps=np.asarray(30.0, dtype=np.float32),
                )

    with split_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split"])
        writer.writeheader()
        for split in ("train", "val", "test"):
            for index in range(3):
                writer.writerow({"sample_id": f"kaggle-{split}-{index}", "split": split})

    return {
        "seed": 7,
        "data": {
            "source": "kaggle",
            "manifest": str(manifest),
            "split_file": str(split_file),
            "landmarks_dir": str(landmarks_dir),
            "max_frames": 4,
            "noise_std": 0.0,
            "rotation_degrees": 0,
            "speed_range": [1.0, 1.0],
        },
        "model": {"name": "landmark_gru", "hidden_size": 8, "num_layers": 1, "num_classes": 32, "dropout": 0.0},
        "train": {
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "batch_size": 3,
            "epochs": 1,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "early_stopping_patience": 2,
            "num_workers": 0,
        },
    }


def _read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_build_datasets_supports_arbitrary_splits_and_static_only(tmp_path):
    config = _mini_config(tmp_path)

    datasets, _collate = build_datasets(config, root=tmp_path, splits=("test",))
    assert set(datasets) == {"test"}
    assert len(datasets["test"]) == 3

    static_config = {**config, "model": {"name": "static_mlp", "num_classes": 32, "dropout": 0.0}}
    static_config["data"] = {**config["data"], "static_only": True}
    static_datasets, _collate = build_datasets(static_config, root=tmp_path, splits=("train", "test"))
    assert len(static_datasets["train"]) == 2
    assert len(static_datasets["test"]) == 2
    assert all(sample[1] in {LABEL_ID["A"], LABEL_ID["B"]} for sample in static_datasets["test"].samples)


def test_predict_test_cli_appends_once_and_eval_reads_both_splits(tmp_path):
    config = _mini_config(tmp_path)
    run_dir = run_training(
        config,
        run_name="tiny_prediction",
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        device="cpu",
    )
    before = _read_rows(run_dir / "preds.csv")
    before_val = [row for row in before if row["split"] == "val"]

    command = [sys.executable, str(ROOT / "scripts" / "21_predict_test.py"), "--run", str(run_dir)]
    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    first = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr

    after = _read_rows(run_dir / "preds.csv")
    assert [row for row in after if row["split"] == "val"] == before_val
    test_rows = [row for row in after if row["split"] == "test"]
    assert len(test_rows) == 3
    assert all(row["sample_id"].startswith("kaggle-test-") for row in test_rows)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"val", "test"}

    second = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    assert second.returncode != 0
    assert "Test predictions already exist" in second.stderr
