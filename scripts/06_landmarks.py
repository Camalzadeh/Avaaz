"""Extract a reproducible pilot of Avaaz hand landmarks from the manifest."""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import random
from zipfile import BadZipFile, ZipFile

from avaaz.data.landmarks import extract_image, extract_video, make_landmarker, save_landmarks


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def select_samples(manifest, limit, seed):
    required = {"sample_id", "source", "path", "media", "fps"}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        rows = sorted(reader, key=lambda row: row["sample_id"])
    if not rows:
        raise ValueError("Manifest has no samples")
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.csv")
    parser.add_argument("--kaggle", type=Path, default=RAW / "AzSL Dataset")
    parser.add_argument("--zenodo", type=Path, default=RAW / "AzSLD/AzSLD_Fingerspelling.zip")
    parser.add_argument("--model", type=Path, default=RAW / "hand_landmarker.task")
    parser.add_argument("--output", type=Path, default=ROOT / "data/landmarks")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}. Pass --model PATH.")

    try:
        rows = select_samples(args.manifest, args.limit, args.seed)
        with ExitStack() as resources:
            archive = (
                resources.enter_context(ZipFile(args.zenodo))
                if any(row["source"] == "azslfs" for row in rows)
                else None
            )
            landmarker = resources.enter_context(make_landmarker(args.model))
            for row in rows:
                sample_id, source, path, media = (
                    row["sample_id"], row["source"], row["path"], row["media"]
                )
                try:
                    if source == "kaggle" and media == "video":
                        arrays = extract_video(landmarker, args.kaggle / path, float(row["fps"] or 0))
                    elif source == "kaggle" and media == "image":
                        arrays = extract_image(landmarker, (args.kaggle / path).read_bytes())
                    elif source == "azslfs" and media == "image":
                        arrays = extract_image(landmarker, archive.read(path))
                    else:
                        raise ValueError(f"Unsupported source/media: {source}/{media}")
                    save_landmarks(args.output / source / f"{sample_id}.npz", *arrays)
                except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
                    raise ValueError(f"{sample_id} ({path}): {error}") from error
    except (ImportError, OSError, ValueError, RuntimeError, BadZipFile) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {len(rows)} landmark archives to {args.output}")


if __name__ == "__main__":
    main()
