"""Tests for AzSLD clip dataset and cross-domain evaluation script."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from avaaz.data.azsld_clips import AzsldClipDataset
from avaaz.data.landmark_sequences import collate_landmark_sequences
from avaaz.data.landmarks import save_landmarks
from avaaz.labels import LABEL_ID
from avaaz.models.landmark_gru import LandmarkGRU
from avaaz.train import run_training

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def single_torch_thread():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def _write_synthetic_azsld(root):
    landmarks_dir = root / "azsld_landmarks"
    landmarks_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    n_frames = 30
    xyz = rng.normal(size=(n_frames, 2, 21, 3)).astype(np.float32)
    present = np.ones((n_frames, 2), dtype=bool)
    score = np.ones((n_frames, 2), dtype=np.float32)
    save_landmarks(landmarks_dir / "azsld-1-rec1.npz", xyz, present, score, np.float32(30.0))

    annotations = root / "azsld_letters.csv"
    with annotations.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["sample_id", "recording_id", "sentence", "letter", "label", "start", "end"],
        )
        writer.writeheader()
        writer.writerow({
            "sample_id": "azsld-1-rec1-00",
            "recording_id": "azsld-1-rec1",
            "sentence": 1,
            "letter": "A",
            "label": LABEL_ID["A"],
            "start": 2,
            "end": 9,
        })
        writer.writerow({
            "sample_id": "azsld-1-rec1-01",
            "recording_id": "azsld-1-rec1",
            "sentence": 1,
            "letter": "B",
            "label": LABEL_ID["B"],
            "start": 12,
            "end": 22,
        })
        writer.writerow({
            "sample_id": "azsld-1-rec1-02",
            "recording_id": "azsld-1-rec1",
            "sentence": 2,
            "letter": "Ç",
            "label": LABEL_ID["Ç"],
            "start": 5,
            "end": 14,
        })

    split_file = root / "azsld.csv"
    with split_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split"])
        writer.writeheader()
        writer.writerow({"sample_id": "azsld-1-rec1-00", "split": "val"})
        writer.writerow({"sample_id": "azsld-1-rec1-01", "split": "val"})
        writer.writerow({"sample_id": "azsld-1-rec1-02", "split": "test"})

    return annotations, split_file, landmarks_dir


def _train_tiny_kaggle_run(root):
    manifest = root / "manifest.csv"
    split_file = root / "kaggle.csv"
    landmarks_dir = root / "kaggle_landmarks"
    landmarks_dir.mkdir(parents=True, exist_ok=True)

    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "source", "path", "letter", "label", "media"])
        writer.writeheader()
        for split in ("train", "val"):
            for index, letter in enumerate(("A", "B")):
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
                xyz = rng.normal(size=(2, 2, 21, 3)).astype(np.float32)
                present = np.ones((2, 2), dtype=bool)
                score = np.ones((2, 2), dtype=np.float32)
                save_landmarks(landmarks_dir / f"{sample_id}.npz", xyz, present, score, np.float32(25.0))

    with split_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split"])
        writer.writeheader()
        for split in ("train", "val"):
            for index in range(2):
                writer.writerow({"sample_id": f"kaggle-{split}-{index}", "split": split})

    config = {
        "seed": 7,
        "data": {
            "source": "kaggle",
            "manifest": str(manifest),
            "split_file": str(split_file),
            "landmarks_dir": str(landmarks_dir),
            "max_frames": 64,
            "noise_std": 0.0,
            "rotation_degrees": 0,
            "speed_range": [1.0, 1.0],
        },
        "model": {"name": "landmark_gru", "hidden_size": 8, "num_layers": 1, "num_classes": 32, "dropout": 0.0},
        "train": {
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "batch_size": 2,
            "epochs": 1,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "early_stopping_patience": 2,
            "num_workers": 0,
        },
    }
    return run_training(
        config,
        run_name="tiny_gru",
        runs_dir=root / "runs",
        checkpoints_dir=root / "checkpoints",
        device="cpu",
    )


def test_clip_length_and_label(tmp_path):
    annotations, split_file, landmarks_dir = _write_synthetic_azsld(tmp_path)
    dataset = AzsldClipDataset(annotations, split_file, landmarks_dir, split="val", max_frames=64)

    assert len(dataset) == 2
    first = dataset[0]
    second = dataset[1]
    assert first["x"].shape == (9 - 2 + 1, 2, 21, 3)
    assert first["label"] == LABEL_ID["A"]
    assert second["x"].shape == (22 - 12 + 1, 2, 21, 3)
    assert second["label"] == LABEL_ID["B"]

    capped = AzsldClipDataset(annotations, split_file, landmarks_dir, split="val", max_frames=5)
    assert capped[0]["x"].shape[0] == 5


def test_batch_passes_through_landmark_gru(tmp_path):
    annotations, split_file, landmarks_dir = _write_synthetic_azsld(tmp_path)
    dataset = AzsldClipDataset(annotations, split_file, landmarks_dir, split="val", max_frames=64)
    batch = collate_landmark_sequences([dataset[0], dataset[1]])

    model = LandmarkGRU(hidden_size=8, dropout=0.0).eval()
    with torch.no_grad():
        logits = model(batch["x"], batch["mask"])
    assert logits.shape == (2, 32)


def test_cross_domain_script_passes_eval(tmp_path):
    run_dir = _train_tiny_kaggle_run(tmp_path)
    annotations, split_file, landmarks_dir = _write_synthetic_azsld(tmp_path)
    out_dir = tmp_path / "runs" / "tiny_gru_on_azsld"

    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    cross_domain = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "25_cross_domain.py"),
            "--run",
            str(run_dir),
            "--split",
            "val",
            "--annotations",
            str(annotations),
            "--split-file",
            str(split_file),
            "--landmarks-dir",
            str(landmarks_dir),
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert cross_domain.returncode == 0, cross_domain.stderr
    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "preds.csv").is_file()

    evaluated = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--run", str(out_dir)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert evaluated.returncode == 0, evaluated.stderr
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "val" in metrics
    assert "azsld" in metrics["val"]["by_source"]
    assert metrics["val"]["classes_evaluated"] == 2

    test_run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "25_cross_domain.py"),
            "--run",
            str(run_dir),
            "--split",
            "test",
            "--annotations",
            str(annotations),
            "--split-file",
            str(split_file),
            "--landmarks-dir",
            str(landmarks_dir),
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert test_run.returncode == 0, test_run.stderr

    repeat_test = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "25_cross_domain.py"),
            "--run",
            str(run_dir),
            "--split",
            "test",
            "--annotations",
            str(annotations),
            "--split-file",
            str(split_file),
            "--landmarks-dir",
            str(landmarks_dir),
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert repeat_test.returncode != 0
    assert "Test predictions already exist" in repeat_test.stderr

    evaluated_both = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--run", str(out_dir)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert evaluated_both.returncode == 0, evaluated_both.stderr
    metrics_both = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics_both) == {"val", "test"}