import re
import zipfile
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from avaaz.labels import LETTERS, LABEL_ID, DYNAMIC


COLUMNS = [
    "sample_id",
    "source",
    "path",
    "letter",
    "label",
    "kind",
    "media",
    "width",
    "height",
    "n_frames",
    "fps",
]


def fix_letter(name):
    name = unicodedata.normalize("NFC", name)

    if name in LETTERS:
        return name

    try:
        fixed = name.encode("cp437").decode("utf-8")
        fixed = unicodedata.normalize("NFC", fixed)

        if fixed in LETTERS:
            return fixed

    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    raise ValueError(f"Unknown letter: {name}")


def image_metadata(image_bytes):
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Cannot decode image")

    height, width = image.shape[:2]

    return width, height, 1, None


def video_metadata(path):
    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))

        if width <= 0 or height <= 0 or frames <= 1 or fps <= 0:
            raise ValueError(f"Invalid video metadata: {path}")

        return width, height, frames, fps

    finally:
        capture.release()


def make_row(source, number, path, letter, media, metadata):
    label = LABEL_ID[letter]
    width, height, frames, fps = metadata

    return {
        "sample_id": f"{source}-{label:02d}-{number}",
        "source": source,
        "path": path,
        "letter": letter,
        "label": label,
        "kind": "dynamic" if letter in DYNAMIC else "static",
        "media": media,
        "width": width,
        "height": height,
        "n_frames": frames,
        "fps": fps,
    }


def scan_kaggle(dataset_dir, repo_root):
    dataset_dir = Path(dataset_dir)
    repo_root = Path(repo_root)
    rows = []

    for folder in sorted(dataset_dir.iterdir()):
        if not folder.is_dir():
            continue

        letter = fix_letter(folder.name)

        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue

            extension = path.suffix.lower()

            if extension not in {".jpg", ".jpeg", ".mp4"}:
                continue

            match = re.search(r"(\d+)$", path.stem)

            if match is None:
                raise ValueError(f"Invalid filename: {path.name}")

            number = int(match.group(1))

            if extension == ".mp4":
                media = "video"
                metadata = video_metadata(path)
            else:
                media = "image"
                metadata = image_metadata(path.read_bytes())

            rows.append(
                make_row(
                    "kaggle",
                    number,
                    path.relative_to(repo_root).as_posix(),
                    letter,
                    media,
                    metadata,
                )
            )

    return rows


def scan_zenodo(zip_path, repo_root):
    zip_path = Path(zip_path)
    repo_root = Path(repo_root)

    rows = []
    counters = {}

    with zipfile.ZipFile(zip_path) as archive:
        for member in sorted(archive.namelist()):
            path = Path(member)

            if path.suffix.lower() not in {".jpg", ".jpeg"}:
                continue

            if "__MACOSX" in path.parts:
                continue

            if path.name.startswith("."):
                continue

            letter = None

            for part in reversed(path.parts[:-1]):
                try:
                    letter = fix_letter(part)
                    break
                except ValueError:
                    continue

            if letter is None:
                raise ValueError(f"Cannot identify letter: {member}")

            counters[letter] = counters.get(letter, 0) + 1

            metadata = image_metadata(archive.read(member))

            relative_zip = zip_path.relative_to(repo_root).as_posix()

            rows.append(
                make_row(
                    "azslfs",
                    counters[letter],
                    f"{relative_zip}::{member}",
                    letter,
                    "image",
                    metadata,
                )
            )

    return rows


def build_manifest(kaggle_dir, zenodo_zip, output, repo_root):
    rows = scan_kaggle(kaggle_dir, repo_root)
    rows.extend(scan_zenodo(zenodo_zip, repo_root))

    manifest = pd.DataFrame(rows, columns=COLUMNS)

    if manifest.empty:
        raise ValueError("No samples found")

    if manifest["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs detected")

    manifest = manifest.sort_values(
        ["source", "label", "sample_id"]
    ).reset_index(drop=True)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(output, index=False, encoding="utf-8")

    return manifest