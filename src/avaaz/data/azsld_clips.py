"""Clip-level AzSLD landmark dataset for cross-domain evaluation."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from avaaz.data.azsld_sequences import slice_recording
from avaaz.data.landmark_sequences import _read_rows
from avaaz.data.landmarks import normalize_landmarks, resample_landmarks
from avaaz.labels import LABEL_ID


class AzsldClipDataset(Dataset):
    """Slice whole-recording AzSLD landmarks into letter clips."""

    def __init__(
        self,
        annotations,
        split_file,
        landmarks_dir,
        *,
        split,
        max_frames=64,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if max_frames < 2:
            raise ValueError("Invalid frame limit")

        split_by_id = {}
        for row in _read_rows(split_file):
            sample_id = str(row["sample_id"]).strip()
            if sample_id in split_by_id:
                raise ValueError(f"Repeated split membership for {sample_id}")
            split_by_id[sample_id] = row["split"]

        annotations_by_id = {}
        for row in _read_rows(annotations):
            sample_id = str(row["sample_id"]).strip()
            if sample_id in annotations_by_id:
                raise ValueError(f"Duplicate sample_id in annotations: {sample_id}")
            annotations_by_id[sample_id] = row

        landmarks_root = Path(landmarks_dir)
        self.samples = []
        for sample_id, row_split in split_by_id.items():
            if row_split != split:
                continue
            if sample_id not in annotations_by_id:
                raise ValueError(f"Split sample is missing from annotations: {sample_id}")
            row = annotations_by_id[sample_id]
            recording_id = str(row["recording_id"]).strip()
            letter = str(row["letter"]).strip()
            if letter not in LABEL_ID:
                raise ValueError(f"Unknown AzSL letter: {letter}")
            label = LABEL_ID[letter]
            start = int(row["start"])
            end = int(row["end"])
            path = landmarks_root / f"{recording_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing landmark archive for {recording_id}: {path}")
            self.samples.append((sample_id, recording_id, start, end, label, path))

        if not self.samples:
            raise ValueError(f"No samples for azsld/{split}")

        self.split = split
        self.max_frames = max_frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id, _recording_id, start, end, label, path = self.samples[index]
        with np.load(path, allow_pickle=False) as data:
            xyz, present, score = (data[key] for key in ("xyz", "present", "score"))
            fps = float(data["fps"])

        xyz, present, score = slice_recording(xyz, present, score, start, end)
        xyz = normalize_landmarks(xyz, present)
        if len(xyz) > self.max_frames:
            xyz, _, _ = resample_landmarks(xyz, present, score, fps, self.max_frames)

        return {
            "x": torch.from_numpy(xyz),
            "mask": torch.ones(len(xyz), dtype=torch.bool),
            "label": label,
            "sample_id": sample_id,
        }