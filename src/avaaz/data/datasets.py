"""RGB image and video datasets used by the small CNN and later RGB models."""

from __future__ import annotations

import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from avaaz.data.media import opencv_path
from avaaz.labels import LABEL_ID

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 224
DEFAULT_VIDEO_FRAMES = 8


def preprocess_rgb(image, image_size=DEFAULT_IMAGE_SIZE):
    """Convert a BGR OpenCV frame to a normalized, aspect-preserving RGB tensor."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a decoded three-channel image")
    if not isinstance(image_size, int) or image_size < 1:
        raise ValueError("image_size must be a positive integer")

    height, width = image.shape[:2]
    scale = min(image_size / width, image_size / height)
    resized_width = max(1, min(image_size, int(round(width * scale))))
    resized_height = max(1, min(image_size, int(round(height * scale))))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))


def _augment_rgb_clip(frames):
    """Apply the same crop, rotation and brightness to every frame in a clip."""
    scale = random.uniform(0.9, 1.0)
    x_offset = random.random()
    y_offset = random.random()
    angle = random.uniform(-10.0, 10.0)
    brightness = random.uniform(0.85, 1.15)

    augmented = []
    for frame in frames:
        height, width = frame.shape[:2]
        crop_height = max(1, round(height * scale))
        crop_width = max(1, round(width * scale))
        top = round((height - crop_height) * y_offset)
        left = round((width - crop_width) * x_offset)
        crop = frame[top : top + crop_height, left : left + crop_width]
        center = ((crop_width - 1) / 2, (crop_height - 1) / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(crop, matrix, (crop_width, crop_height))
        adjusted = np.clip(rotated.astype(np.float32) * brightness, 0, 255)
        augmented.append(adjusted.astype(np.uint8))
    return augmented


def _decode_image(contents):
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image")
    return image


def _read_zip_member(path, fallback_zip=None):
    """Read a member from ``archive.zip::member`` or a configured fallback ZIP."""
    raw_path = str(path)
    archive_path = None
    member = raw_path
    if "::" in raw_path:
        archive_name, member = raw_path.split("::", maxsplit=1)
        if archive_name and archive_name.lower() not in {"zip", "archive"}:
            candidate = Path(archive_name).expanduser()
            if candidate.is_file():
                archive_path = candidate
    if archive_path is None and fallback_zip is not None:
        archive_path = Path(fallback_zip)
    if archive_path is None:
        raise ValueError(f"No ZIP archive configured for member: {member}")

    with zipfile.ZipFile(archive_path) as archive:
        return archive.read(member.lstrip("/\\"))


def _read_video_frames(path, frame_count):
    """Read uniformly spaced frames without loading the whole video into memory."""
    frames = []
    with opencv_path(path) as readable_path:
        capture = cv2.VideoCapture(str(readable_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open video: {path}")
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total > 0:
                indices = np.linspace(0, total - 1, num=frame_count).round().astype(int)
                wanted = set(indices.tolist())
                current = 0
                last = max(wanted)
                while current <= last:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if current in wanted:
                        frames.append(frame)
                    current += 1
            else:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
        finally:
            capture.release()

    if not frames:
        raise ValueError(f"Video has no readable frames: {path}")
    if len(frames) != frame_count:
        picks = np.linspace(0, len(frames) - 1, num=frame_count).round().astype(int)
        frames = [frames[index] for index in picks]
    return frames


class ImageDataset(Dataset):
    """Read one source or a combined Kaggle/AzSLD split from the project CSVs.

    ``split_files`` may be one split CSV or a mapping such as
    ``{"kaggle": "data/splits/kaggle.csv", "azslfs": "data/splits/azslfs.csv"}``.
    Kaggle paths are relative to ``kaggle_root``. AzSLD paths are ZIP members;
    paths written as ``archive.zip::member/path.jpg`` are also accepted.
    Set ``augment=True`` to apply clip-consistent augmentation on the train split.
    """

    def __init__(
        self,
        manifest,
        split_files,
        *,
        kaggle_root=None,
        azslfs_zip=None,
        split="train",
        frames_per_video=DEFAULT_VIDEO_FRAMES,
        image_size=DEFAULT_IMAGE_SIZE,
        augment=False,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        if not isinstance(frames_per_video, int) or frames_per_video < 1:
            raise ValueError("frames_per_video must be a positive integer")
        if not isinstance(image_size, int) or image_size < 1:
            raise ValueError("image_size must be a positive integer")

        manifest_frame = _read_table(manifest)
        required_manifest = {"sample_id", "source", "path", "letter", "label", "media"}
        missing = required_manifest - set(manifest_frame.columns)
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        if manifest_frame["sample_id"].astype(str).duplicated().any():
            raise ValueError("Manifest sample_id values must be unique")

        split_tables = _read_split_tables(split_files)
        selected = []
        for source, table in split_tables.items():
            if not {"sample_id", "split"}.issubset(table.columns):
                raise ValueError(f"{source} split file must have sample_id and split columns")
            if table["sample_id"].astype(str).duplicated().any():
                raise ValueError(f"{source} split file contains duplicate sample IDs")
            selected.extend(
                table.loc[table["split"].astype(str) == split, "sample_id"].astype(str).tolist()
            )
        if len(selected) != len(set(selected)):
            raise ValueError("A sample_id appears in more than one split file")

        manifest_frame["sample_id"] = manifest_frame["sample_id"].astype(str)
        chosen = manifest_frame.set_index("sample_id", drop=False).reindex(selected)
        if chosen["source"].isna().any():
            missing_id = chosen.index[chosen["source"].isna()][0]
            raise ValueError(f"Split file contains an ID missing from the manifest: {missing_id}")
        if not chosen.index.is_unique:
            raise ValueError("Selected sample IDs must be unique")
        if chosen["label"].isna().any():
            raise ValueError("Manifest labels must not be empty")

        for row in chosen.itertuples(index=False):
            if row.letter not in LABEL_ID or int(row.label) != LABEL_ID[row.letter]:
                raise ValueError(f"Invalid label for sample {row.sample_id}: {row.letter}/{row.label}")
            if row.source not in {"kaggle", "azslfs"}:
                raise ValueError(f"Unknown source for sample {row.sample_id}: {row.source}")
            if row.media not in {"image", "video"}:
                raise ValueError(f"Unknown media type for sample {row.sample_id}: {row.media}")

        self.rows = chosen.reset_index(drop=True)
        self.kaggle_root = Path(kaggle_root) if kaggle_root is not None else None
        self.azslfs_zip = Path(azslfs_zip) if azslfs_zip is not None else None
        self.frames_per_video = frames_per_video
        self.image_size = image_size
        self.augment = augment and split == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        path = str(row["path"])
        if row["media"] == "video":
            video_path = self._kaggle_path(path)
            frames = _read_video_frames(video_path, self.frames_per_video)
            if self.augment:
                frames = _augment_rgb_clip(frames)
            x = torch.stack([preprocess_rgb(frame, self.image_size) for frame in frames])
            mask = torch.ones(self.frames_per_video, dtype=torch.bool)
            return {
                "x": x,
                "mask": mask,
                "label": int(row["label"]),
                "sample_id": str(row["sample_id"]),
            }

        if row["source"] == "azslfs" or "::" in path:
            contents = _read_zip_member(path, self.azslfs_zip)
        else:
            contents = self._kaggle_path(path).read_bytes()
        frames = [_decode_image(contents)]
        if self.augment:
            frames = _augment_rgb_clip(frames)
        x = preprocess_rgb(frames[0], self.image_size)
        return {"x": x, "label": int(row["label"]), "sample_id": str(row["sample_id"])}

    def _kaggle_path(self, path):
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        if self.kaggle_root is None:
            raise ValueError("kaggle_root is required to read Kaggle files")
        return self.kaggle_root / candidate


def _read_table(value):
    return value.copy() if isinstance(value, pd.DataFrame) else pd.read_csv(value, dtype=str)


def _read_split_tables(split_files):
    if isinstance(split_files, (str, Path, pd.DataFrame)):
        table = _read_table(split_files)
        if "source" not in table.columns:
            raise ValueError("A single split table must include a source column")
        return {source: part.drop(columns="source") for source, part in table.groupby("source")}
    if not isinstance(split_files, dict) or not split_files:
        raise ValueError("split_files must be a split CSV or a non-empty source-to-CSV mapping")
    return {str(source): _read_table(value) for source, value in split_files.items()}


def collate_rgb(samples):
    """Batch images and videos as padded ``(B, T, C, H, W)`` tensors."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    sequences = [sample["x"].unsqueeze(0) if sample["x"].ndim == 3 else sample["x"] for sample in samples]
    max_frames = max(sequence.shape[0] for sequence in sequences)
    batch_size, channels, height, width = len(samples), *sequences[0].shape[1:]
    batch = sequences[0].new_zeros((batch_size, max_frames, channels, height, width))
    mask = torch.zeros((batch_size, max_frames), dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        if sequence.shape[1:] != (channels, height, width):
            raise ValueError("All samples in a batch must have the same image shape")
        frames = sequence.shape[0]
        batch[index, :frames] = sequence
        mask[index, :frames] = True
    return {
        "x": batch,
        "mask": mask,
        "label": torch.tensor([sample["label"] for sample in samples], dtype=torch.long),
        "sample_id": [sample["sample_id"] for sample in samples],
    }
