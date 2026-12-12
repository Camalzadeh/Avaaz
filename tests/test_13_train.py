import csv
import json

import pytest
import torch
from torch.utils.data import Dataset

from avaaz.train import compute_class_weights, run_training


@pytest.fixture(autouse=True)
def single_torch_thread():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


class TinyLandmarkDataset(Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(13)
        self.samples = torch.randn(8, 1, 2, 21, 3, generator=generator)
        self.labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "x": self.samples[index],
            "label": int(self.labels[index]),
            "sample_id": f"tiny-{index}",
        }


def tiny_config():
    return {
        "seed": 42,
        "data": {},
        "model": {"name": "static_mlp", "dropout": 0.0, "num_classes": 32},
        "train": {
            "optimizer": "Adam",
            "learning_rate": 0.002,
            "batch_size": 4,
            "epochs": 3,
            "weight_decay": 0.0,
            "label_smoothing": 0.1,
            "early_stopping_patience": 5,
        },
    }


def test_class_weights_have_expected_sum_and_zero_for_missing_classes():
    weights = compute_class_weights([0, 0, 1, 2, 2, 2])

    torch.testing.assert_close(weights.sum(), torch.tensor(32.0))
    assert weights[2] < weights[0] < weights[1]
    assert torch.count_nonzero(weights[3:]) == 0


@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_run_writes_all_artifacts_and_resumes_deterministically(tmp_path, legacy_checkpoint):
    config = tiny_config()
    train_dataset = TinyLandmarkDataset()
    val_dataset = TinyLandmarkDataset()
    runs = tmp_path / "runs"
    checkpoints = tmp_path / "checkpoints"

    full_run = run_training(
        config,
        run_name="full",
        runs_dir=runs,
        checkpoints_dir=checkpoints,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device="cpu",
    )
    expected = {"config.yaml", "meta.json", "train_log.csv", "preds.csv", "metrics.json"}
    assert expected.issubset({path.name for path in full_run.iterdir()})
    assert (checkpoints / "full" / "latest.pt").is_file()
    assert (checkpoints / "full" / "best.pt").is_file()

    first_losses = _train_losses(full_run / "train_log.csv")
    assert len(first_losses) == config["train"]["epochs"]
    with (full_run / "meta.json").open(encoding="utf-8") as stream:
        assert json.load(stream)["seed"] == config["seed"]
    with (full_run / "metrics.json").open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    assert set(metrics["val"]) >= {"accuracy", "macro_f1", "per_class", "pairs", "ece"}

    repeat_run = run_training(
        config,
        run_name="repeat",
        runs_dir=runs,
        checkpoints_dir=checkpoints,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device="cpu",
    )
    assert _train_losses(repeat_run / "train_log.csv") == first_losses

    partial_run = run_training(
        config,
        run_name="resumed",
        runs_dir=runs,
        checkpoints_dir=checkpoints,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        stop_after_epoch=1,
        device="cpu",
    )
    checkpoint = checkpoints / "resumed" / "latest.pt"
    if legacy_checkpoint:
        saved = torch.load(checkpoint, weights_only=False)
        del saved["macro_f1_present_classes"]
        # The fixture contains two out of the 32 classes.
        saved["best_macro_f1"] /= 16
        for row in saved["history"]:
            row["val_macro_f1"] /= 16
        torch.save(saved, checkpoint)

    resumed_run = run_training(
        config,
        runs_dir=runs,
        checkpoints_dir=checkpoints,
        resume=checkpoint,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        device="cpu",
    )
    assert partial_run == resumed_run
    assert _train_losses(resumed_run / "train_log.csv") == first_losses
    assert (resumed_run / "train_log.csv").read_text() == (full_run / "train_log.csv").read_text()


def _train_losses(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["train_loss"] for row in csv.DictReader(stream)]
