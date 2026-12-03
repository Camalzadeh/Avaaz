"""Contract checks on small landmark sequences without the real dataset."""

import numpy as np
import pytest
import torch

from avaaz.data.landmark_cleaning import clean_landmarks
from avaaz.data.landmarks import save_landmarks
from avaaz.data.landmark_sequences import (
    LandmarkSequenceDataset,
    augment_landmarks,
    collate_landmark_sequences,
)
from avaaz.models.landmark_gru import LandmarkGRU


def test_dataset_mixes_one_frame_images_and_videos(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("sample_id,source,label\na,kaggle,0\nb,kaggle,3\nc,kaggle,4\n")
    splits = tmp_path / "kaggle.csv"
    splits.write_text("sample_id,split\na,val\nb,val\nc,val\n")
    report = tmp_path / "report.csv"
    report.write_text(
        "sample_id,n_frames,hand_ratio,keep,reason\n"
        "a,1,1.0,True,\nb,4,0.75,True,\nc,1,0.0,False,no_hand\n"
    )
    for sample_id, frames, fps in [("a", 1, 0), ("b", 4, 25)]:
        xyz = np.full((frames, 2, 21, 3), 0.2, dtype=np.float32)
        xyz[:, 0, 1, 0] = 0.5
        present = np.zeros((frames, 2), dtype=bool)
        present[:, 0] = True
        score = present.astype(np.float32)
        if fps:
            score[1, 0] = 0
        result = clean_landmarks(xyz, present, score, video=bool(fps))
        save_landmarks(
            tmp_path / f"{sample_id}.npz",
            result.xyz, result.present, result.score, np.float32(fps),
        )

    dataset = LandmarkSequenceDataset(manifest, splits, tmp_path, split="val", report=report)
    assert dataset[0]["x"].shape == (1, 2, 21, 3)
    batch = collate_landmark_sequences([dataset[0], dataset[1]])
    assert batch["x"].shape == (2, 4, 2, 21, 3)
    assert batch["mask"].tolist() == [[True, False, False, False], [True] * 4]
    assert batch["label"].tolist() == [0, 3]
    assert batch["sample_id"] == ["a", "b"]
    assert torch.count_nonzero(batch["x"][:, :, 1]) == 0
    assert torch.count_nonzero(batch["x"][:, :, :, 0]) == 0
    assert batch["x"][1, 1, 0, 1, 0] == 1

    report.write_text("sample_id,keep\na,True\n")
    with pytest.raises(ValueError, match="missing from the landmark report: b"):
        LandmarkSequenceDataset(manifest, splits, tmp_path, split="val", report=report)


def test_augmentation_changes_speed_without_filling_missing_hands():
    xyz = np.zeros((5, 2, 21, 3), dtype=np.float32)
    xyz[:, 0, 1:, 0] = 1
    present = np.tile([True, False], (5, 1))
    score = present.astype(np.float32)
    augmented, mask, scores = augment_landmarks(
        xyz, present, score, 25, noise_std=0.01, rotation_degrees=10,
        speed_range=(2, 2), rng=np.random.default_rng(0),
    )
    assert augmented.shape == (3, 2, 21, 3)
    assert not np.array_equal(augmented, xyz[::2])
    assert np.all(augmented[~mask] == 0)
    assert np.all(augmented[..., 0, :] == 0)
    np.testing.assert_array_equal(scores, mask)


def test_gru_logits_ignore_padding_even_with_nonzero_values():
    model = LandmarkGRU(hidden_size=8).eval()
    x = torch.randn(2, 4, 2, 21, 3)
    mask = torch.tensor([[True, False, False, False], [True, True, True, True]])
    with torch.no_grad():
        logits = model(x, mask)
        expected = torch.cat([model(x[:1, :1]), model(x[1:])])
    assert logits.shape == (2, 32)
    torch.testing.assert_close(logits, expected)


def test_gru_overfits_a_tiny_batch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = LandmarkGRU(hidden_size=8, dropout=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
        x = torch.ones(2, 3, 2, 21, 3)
        x[1].neg_()
        mask = torch.tensor([[True, False, False], [True, True, True]])
        y = torch.tensor([0, 3])
        for _ in range(30):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x, mask), y)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(x, mask)
        assert logits.argmax(dim=1).tolist() == y.tolist()
        assert torch.nn.functional.cross_entropy(logits, y).item() < 0.1
