"""Join split membership with landmark archives and prepare GRU batches."""

import csv
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from avaaz.data.landmarks import normalize_landmarks, resample_landmarks


def augment_landmarks(xyz, present, score, fps, *, noise_std, rotation_degrees, speed_range, rng):
    if fps > 0 and len(xyz) > 1:
        speed = rng.uniform(*speed_range)
        length = max(2, round((len(xyz) - 1) / speed) + 1)
        xyz, present, score = resample_landmarks(xyz, present, score, fps, length)

    angle = np.deg2rad(rng.uniform(-rotation_degrees, rotation_degrees))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]], dtype=np.float32)
    rotated = xyz @ rotation
    noise = rng.normal(0, noise_std, size=xyz.shape).astype(np.float32)
    # Preserve the wrist origin and the zero slots of missing hands.
    noise[..., 0, :] = 0
    xyz = np.where(present[..., None, None], rotated + noise, 0)
    return xyz, present, score


def _read_rows(path):
    if hasattr(path, "columns") and hasattr(path, "to_dict"):
        return path.to_dict(orient="records")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class LandmarkSequenceDataset(Dataset):
    def __init__(
        self, manifest, split_file, landmarks_dir, *, split, source="kaggle",
        report=None, max_frames=64, noise_std=0.01, rotation_degrees=10,
        speed_range=(0.8, 1.25), seed=0,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if max_frames < 2 or noise_std < 0 or rotation_degrees < 0:
            raise ValueError("Invalid frame limit, noise, or rotation")
        if len(speed_range) != 2 or not 0 < speed_range[0] <= speed_range[1]:
            raise ValueError("speed_range must contain two ordered positive values")

        labels = {row["sample_id"]: int(row["label"]) for row in _read_rows(manifest)
                  if row["source"] == source}
        decisions = None
        if report is not None:
            decisions = {}
            for row in _read_rows(report):
                sample_id = row["sample_id"]
                keep = row["keep"].strip().lower()
                if sample_id in decisions or keep not in {"true", "false", "0", "1"}:
                    raise ValueError(f"Invalid landmark report decision for {sample_id}")
                decisions[sample_id] = keep in {"true", "1"}

        self.samples = []
        seen = set()
        for row in _read_rows(split_file):
            sample_id = row["sample_id"]
            if sample_id in seen:
                raise ValueError(f"Repeated split membership for {sample_id}")
            seen.add(sample_id)
            if row["split"] != split:
                continue
            if sample_id not in labels:
                raise ValueError(f"Split sample is missing from the {source} manifest: {sample_id}")
            if decisions is not None:
                if sample_id not in decisions:
                    raise ValueError(f"Split sample is missing from the landmark report: {sample_id}")
                if not decisions[sample_id]:
                    continue
            label = labels[sample_id]
            if not 0 <= label < 32:
                raise ValueError(f"Invalid label for {sample_id}: {label}")
            path = Path(landmarks_dir) / f"{sample_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing landmark archive for {sample_id}: {path}")
            self.samples.append((sample_id, label, path))
        if not self.samples:
            raise ValueError(f"No kept samples for {source}/{split}")

        self.training = split == "train"
        self.max_frames = max_frames
        self.seed = seed
        self.augmentation = partial(
            augment_landmarks, noise_std=noise_std,
            rotation_degrees=rotation_degrees, speed_range=speed_range,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id, label, path = self.samples[index]
        with np.load(path, allow_pickle=False) as data:
            xyz, present, score = (data[key] for key in ("xyz", "present", "score"))
            fps = float(data["fps"])
        if xyz.ndim != 4 or xyz.shape[1:] != (2, 21, 3) or not len(xyz):
            raise ValueError(f"Invalid landmark shape in {path}: {xyz.shape}")
        if present.shape != xyz.shape[:2] or score.shape != present.shape:
            raise ValueError(f"Invalid hand masks or scores in {path}")
        xyz = normalize_landmarks(xyz, present)
        if self.training:
            # Use the DataLoader's seeded torch RNG in each worker.
            rng = np.random.default_rng([self.seed, torch.randint(2**31, ()).item()])
            xyz, present, score = self.augmentation(xyz, present, score, fps, rng=rng)
        if len(xyz) > self.max_frames:
            xyz, _, _ = resample_landmarks(xyz, present, score, fps, self.max_frames)
        return {
            "x": torch.from_numpy(xyz),
            "mask": torch.ones(len(xyz), dtype=torch.bool),
            "label": label,
            "sample_id": sample_id,
        }


def collate_landmark_sequences(items):
    return {
        "x": pad_sequence([item["x"] for item in items], batch_first=True),
        "mask": pad_sequence([item["mask"] for item in items], batch_first=True),
        "label": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "sample_id": [item["sample_id"] for item in items],
    }
