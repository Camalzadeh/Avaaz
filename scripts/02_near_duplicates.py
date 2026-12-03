"""Build the sample_id → group_id mapping consumed by Avaaz's split step."""

import argparse
from collections import defaultdict
import csv
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DYNAMIC_LETTERS = frozenset("ÇDGKÖÜYZ")
FRAME_SUFFIX = re.compile(r"(\d+)$")
ANGLES = np.pi * np.outer(np.arange(8), np.arange(32) + 0.5) / 32
DCT = np.cos(ANGLES)
DCT[0] /= np.sqrt(2)


def perceptual_hash(stream):
    with Image.open(stream) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS))
    coefficients = (DCT @ pixels @ DCT.T).ravel()
    # Exclude the DC coefficient, which mostly represents overall brightness.
    frequencies = coefficients[1:]
    bits = np.packbits(frequencies > np.median(frequencies))
    return int.from_bytes(bits.tobytes(), "big") >> 1


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "source", "path", "media", "letter"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest has no samples")
    ids = set()
    for row in rows:
        if any(not row[column] for column in required):
            raise ValueError(f"Required field is empty for sample {row['sample_id']!r}")
        sample_id = row["sample_id"]
        if sample_id in ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        ids.add(sample_id)
        if row["media"] not in {"image", "video"}:
            raise ValueError(f"Unknown media type for {sample_id}: {row['media']}")
    return rows


def image_hash(row, kaggle_dir, archive):
    source = row["source"]
    path = row["path"]
    try:
        if source == "kaggle":
            return perceptual_hash(kaggle_dir / path)
        if source == "azslfs":
            return perceptual_hash(BytesIO(archive.read(path)))
        raise ValueError(f"Unknown image source: {source}")
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        raise ValueError(f"Cannot hash {row['sample_id']} ({path}): {error}") from error


def build_groups(rows, kaggle_dir, archive, threshold, frame_gap):
    parents = list(range(len(rows)))
    sizes = [1] * len(rows)

    def find(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def merge(left, right):
        left, right = find(left), find(right)
        if left == right:
            return
        if sizes[left] < sizes[right]:
            left, right = right, left
        parents[right] = left
        sizes[left] += sizes[right]

    # With threshold + 1 disjoint blocks, any matching pair shares at least one block.
    block_count = threshold + 1
    blocks = [
        (63 * i // block_count, (1 << (63 * (i + 1) // block_count - 63 * i // block_count)) - 1)
        for i in range(block_count)
    ]
    buckets = defaultdict(list)
    representatives = {}
    frame_sequences = defaultdict(list)

    for index, row in enumerate(rows):
        if row["media"] != "image":
            continue

        letter = row["letter"]
        if row["source"] == "azslfs" and letter in DYNAMIC_LETTERS:
            member = PurePosixPath(row["path"])
            suffix = FRAME_SUFFIX.search(member.stem)
            if suffix is None:
                raise ValueError(f"No frame number in ZIP member: {member}")
            prefix = member.stem[:suffix.start()]
            frame_sequences[letter, member.parent, prefix].append((int(suffix.group()), index))

        fingerprint = image_hash(row, kaggle_dir, archive)
        hash_key = (letter, fingerprint)
        if hash_key in representatives:
            merge(index, representatives[hash_key])
            continue

        candidates = set()
        for block, (shift, mask) in enumerate(blocks):
            key = (letter, block, (fingerprint >> shift) & mask)
            candidates.update(buckets[key])
            buckets[key].append((fingerprint, index))
        for other_hash, other_index in candidates:
            if (fingerprint ^ other_hash).bit_count() <= threshold:
                merge(index, other_index)
        representatives[hash_key] = index

    # The ZIP has frame indices but no recording IDs. Nearby indices within a
    # filename sequence are treated as one group, even if the hand has moved.
    for frames in frame_sequences.values():
        frames.sort()
        for (first, left), (second, right) in zip(frames, frames[1:]):
            if second - first <= frame_gap:
                merge(left, right)

    group_ids = {}
    for index, row in enumerate(rows):
        root = find(index)
        sample_id = row["sample_id"]
        group_ids[root] = min(group_ids.get(root, sample_id), sample_id)
    return [group_ids[find(index)] for index in range(len(rows))]


def write_groups(output, rows, group_ids):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "group_id"])
            writer.writerows(
                (row["sample_id"], group_id) for row, group_id in zip(rows, group_ids, strict=True)
            )
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED / "manifest.csv")
    parser.add_argument("--kaggle", type=Path, default=RAW / "AzSL Dataset")
    parser.add_argument("--zenodo", type=Path, default=RAW / "AzSLD" / "AzSLD_Fingerspelling.zip")
    parser.add_argument("--output", type=Path, default=PROCESSED / "near_dups.csv")
    parser.add_argument("--threshold", type=int, choices=range(13), default=6,
                        help="Maximum Hamming distance between hashes (default: 6)")
    parser.add_argument("--frame-gap", type=int, default=1,
                        help="Maximum index gap for consecutive AzSLD frames (default: 1)")
    args = parser.parse_args()
    if args.frame_gap < 0:
        parser.error("--frame-gap must be nonnegative")
    if args.manifest.resolve() == args.output.resolve():
        parser.error("--output must not overwrite the manifest")

    try:
        rows = read_manifest(args.manifest)
        needs_zip = any(row["source"] == "azslfs" and row["media"] == "image" for row in rows)
        if needs_zip:
            with ZipFile(args.zenodo) as archive:
                group_ids = build_groups(rows, args.kaggle, archive, args.threshold, args.frame_gap)
        else:
            group_ids = build_groups(rows, args.kaggle, None, args.threshold, args.frame_gap)
        write_groups(args.output, rows, group_ids)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {len(rows)} samples in {len(set(group_ids))} groups to {args.output}")


if __name__ == "__main__":
    main()
