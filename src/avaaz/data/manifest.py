import re
import zipfile
import zlib
from dataclasses import astuple, dataclass, fields
from pathlib import Path, PurePosixPath

import cv2
import pandas as pd

from avaaz.constants import IMAGE_EXTS, VIDEO_EXTS, Media, Source
from avaaz.data.media import image_metadata, video_metadata
from avaaz.labels import LABEL_ID, fix_letter, kind


@dataclass(frozen=True)
class ManifestRow:
    sample_id: str
    source: str
    path: str
    letter: str
    label: int
    kind: str
    media: str
    width: int
    height: int
    n_frames: int
    fps: float | None


COLUMNS = [field.name for field in fields(ManifestRow)]


def file_number(path):
    match = re.search(r"([0-9]+)$", path.stem)
    if match is None:
        raise ValueError(f"Invalid filename: {path.name}")
    return int(match.group(1))


def zip_letter(path):
    for folder in reversed(path.parts[:-1]):
        try:
            return fix_letter(folder)
        except ValueError:
            continue
    raise ValueError("Cannot identify letter from archive folders")


def make_row(source, number, path, letter, media, metadata):
    label = LABEL_ID[letter]
    return ManifestRow(
        sample_id=f"{source.value}-{label:02d}-{number}",
        source=source.value,
        path=path,
        letter=letter,
        label=label,
        kind=kind(letter),
        media=media.value,
        width=metadata.width,
        height=metadata.height,
        n_frames=metadata.n_frames,
        fps=metadata.fps,
    )


def scan_kaggle(dataset_dir, errors):
    dataset_dir = Path(dataset_dir)
    rows = []

    for folder in sorted(dataset_dir.iterdir()):
        if not folder.is_dir():
            continue

        for path in sorted(folder.iterdir()):
            extension = path.suffix.lower()
            if extension not in IMAGE_EXTS | VIDEO_EXTS or not path.is_file():
                continue

            relative_path = path.relative_to(dataset_dir).as_posix()
            try:
                letter = fix_letter(folder.name)
                number = file_number(path)
                if extension in VIDEO_EXTS:
                    media = Media.VIDEO
                    metadata = video_metadata(path)
                else:
                    media = Media.IMAGE
                    metadata = image_metadata(path.read_bytes())
            except (OSError, ValueError, cv2.error) as exc:
                errors.append((relative_path, str(exc)))
                continue

            rows.append(make_row(Source.KAGGLE, number, relative_path, letter, media, metadata))

    return rows


def natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"([0-9]+)", name)]


def scan_zenodo(zip_path, errors):
    rows = []

    with zipfile.ZipFile(zip_path) as archive:
        by_letter = {}
        for entry in archive.infolist():
            member = entry.filename
            path = PurePosixPath(member)
            if entry.is_dir() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            if "__MACOSX" in path.parts or path.name.startswith("."):
                continue
            try:
                letter = zip_letter(path)
            except ValueError as exc:
                errors.append((member, str(exc)))
                continue
            by_letter.setdefault(letter, []).append(entry)

        for letter, entries in by_letter.items():
            entries.sort(key=lambda entry: natural_key(PurePosixPath(entry.filename).name))
            for number, entry in enumerate(entries, start=1):
                try:
                    metadata = image_metadata(archive.read(entry))
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, zlib.error, cv2.error) as exc:
                    errors.append((entry.filename, str(exc)))
                    continue
                rows.append(make_row(Source.AZSLFS, number, entry.filename, letter, Media.IMAGE, metadata))

    return rows


def build_manifest(kaggle_dir, zenodo_zip, output, *, errors=None):
    """Write the manifest and optionally collect skipped (path, reason) pairs."""
    if errors is None:
        errors = []

    rows = scan_kaggle(kaggle_dir, errors)
    rows.extend(scan_zenodo(zenodo_zip, errors))
    if not rows:
        raise ValueError("No readable samples found")

    rows.sort(key=lambda row: (row.source, row.label, int(row.sample_id.rsplit("-", 1)[1])))
    manifest = pd.DataFrame([astuple(row) for row in rows], columns=COLUMNS)
    if manifest["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs detected")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False, encoding="utf-8")

    return manifest
