"""Tests for Task 27 AzSLD training-fraction curve support."""

import csv

import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset, Subset

from avaaz.data.azsld_clips import AzsldClipDataset
from avaaz.data.landmark_sequences import LandmarkSequenceDataset
from avaaz.data.landmarks import save_landmarks
from avaaz.labels import LABEL_ID
from avaaz.train import build_datasets, run_training


@pytest.fixture(autouse=True)
def single_torch_thread():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def _write_synthetic_kaggle_and_azsld(root):
    processed = root / "data" / "processed"
    splits = root / "data" / "splits"
    kaggle_landmarks = root / "data" / "landmarks" / "kaggle"
    azsld_landmarks = root / "data" / "landmarks" / "azsld"
    processed.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)
    kaggle_landmarks.mkdir(parents=True, exist_ok=True)
    azsld_landmarks.mkdir(parents=True, exist_ok=True)

    with (processed / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "source", "path", "letter", "label", "media"])
        writer.writeheader()
        for split in ("train", "val", "test"):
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
                save_landmarks(
                    kaggle_landmarks / f"{sample_id}.npz",
                    rng.normal(size=(2, 2, 21, 3)).astype(np.float32),
                    np.ones((2, 2), dtype=bool),
                    np.ones((2, 2), dtype=np.float32),
                    np.float32(25.0),
                )

    with (splits / "kaggle.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split"])
        writer.writeheader()
        for split in ("train", "val", "test"):
            for index in range(2):
                writer.writerow({"sample_id": f"kaggle-{split}-{index}", "split": split})

    # 4 AzSLD train recordings with different clip counts + 1 val recording.
    azsld_rows = [
        ("azsld-1-rec1-00", "azsld-1-rec1", 1, "A", 1, 5, "train"),
        ("azsld-1-rec1-01", "azsld-1-rec1", 1, "B", 8, 12, "train"),
        ("azsld-2-rec2-00", "azsld-2-rec2", 2, "A", 1, 5, "train"),
        ("azsld-3-rec3-00", "azsld-3-rec3", 3, "B", 1, 5, "train"),
        ("azsld-3-rec3-01", "azsld-3-rec3", 3, "A", 7, 11, "train"),
        ("azsld-3-rec3-02", "azsld-3-rec3", 3, "B", 13, 17, "train"),
        ("azsld-4-rec4-00", "azsld-4-rec4", 4, "A", 1, 5, "train"),
        ("azsld-5-rec5-00", "azsld-5-rec5", 5, "A", 1, 5, "val"),
    ]
    for rec_id in ("azsld-1-rec1", "azsld-2-rec2", "azsld-3-rec3", "azsld-4-rec4", "azsld-5-rec5"):
        rng = np.random.default_rng(sum(ord(ch) for ch in rec_id))
        save_landmarks(
            azsld_landmarks / f"{rec_id}.npz",
            rng.normal(size=(24, 2, 21, 3)).astype(np.float32),
            np.ones((24, 2), dtype=bool),
            np.ones((24, 2), dtype=np.float32),
            np.float32(30.0),
        )

    with (processed / "azsld_letters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["sample_id", "recording_id", "sentence", "letter", "label", "start", "end"],
        )
        writer.writeheader()
        for sample_id, rec_id, sentence, letter, start, end, _split in azsld_rows:
            writer.writerow({
                "sample_id": sample_id,
                "recording_id": rec_id,
                "sentence": sentence,
                "letter": letter,
                "label": LABEL_ID[letter],
                "start": start,
                "end": end,
            })

    with (splits / "azsld.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split"])
        writer.writeheader()
        for sample_id, _rec_id, _sentence, _letter, _start, _end, split in azsld_rows:
            writer.writerow({"sample_id": sample_id, "split": split})

    return {
        "seed": 7,
        "data": {
            "source": "kaggle",
            "manifest": "data/processed/manifest.csv",
            "split_file": "data/splits/kaggle.csv",
            "landmarks_dir": "data/landmarks/kaggle",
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


def _selected_azsld_recordings(train_dataset):
    azsld_subset = train_dataset.datasets[1]
    assert isinstance(azsld_subset, Subset)
    assert isinstance(azsld_subset.dataset, AzsldClipDataset)
    return {azsld_subset.dataset.samples[index][1] for index in azsld_subset.indices}


def test_without_azsld_fraction_keeps_previous_behavior(tmp_path):
    config = _write_synthetic_kaggle_and_azsld(tmp_path)
    datasets, _collate = build_datasets(config, root=tmp_path, seed=0)

    assert isinstance(datasets["train"], LandmarkSequenceDataset)
    assert isinstance(datasets["val"], LandmarkSequenceDataset)
    assert len(datasets["train"]) == 2


def test_azsld_fraction_selects_half_of_train_recordings_deterministically(tmp_path):
    config = _write_synthetic_kaggle_and_azsld(tmp_path)
    config["data"]["azsld_fraction"] = 0.5

    first, _ = build_datasets(config, root=tmp_path, seed=42)
    second, _ = build_datasets(config, root=tmp_path, seed=42)

    assert isinstance(first["train"], ConcatDataset)
    assert isinstance(first["val"], LandmarkSequenceDataset)
    assert len(first["val"]) == 2

    first_recs = _selected_azsld_recordings(first["train"])
    second_recs = _selected_azsld_recordings(second["train"])
    assert first_recs == second_recs
    assert len(first_recs) == 2

    # Every clip belonging to each chosen recording must be included.
    azsld_subset = first["train"].datasets[1]
    expected_clip_count = sum(
        1 for sample in azsld_subset.dataset.samples if sample[1] in first_recs
    )
    assert len(azsld_subset) == expected_clip_count

    # Validation and test splits do not touch AzSLD train data.
    test_only, _ = build_datasets(config, root=tmp_path, seed=42, splits=("test",))
    assert isinstance(test_only["test"], LandmarkSequenceDataset)


def test_run_training_works_with_azsld_fraction(tmp_path):
    config = _write_synthetic_kaggle_and_azsld(tmp_path)
    config["data"]["azsld_fraction"] = 0.5
    for key in ("manifest", "split_file", "landmarks_dir"):
        config["data"][key] = str(tmp_path / config["data"][key])
    config["data"]["azsld_annotations"] = str(tmp_path / "data" / "processed" / "azsld_letters.csv")
    config["data"]["azsld_split_file"] = str(tmp_path / "data" / "splits" / "azsld.csv")
    config["data"]["azsld_landmarks_dir"] = str(tmp_path / "data" / "landmarks" / "azsld")

    run_dir = run_training(
        config,
        run_name="tiny_azsld_curve",
        runs_dir=tmp_path / "runs",
        checkpoints_dir=tmp_path / "checkpoints",
        device="cpu",
    )
    assert (run_dir / "metrics.json").is_file()