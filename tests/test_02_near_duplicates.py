import csv
from io import BytesIO
from pathlib import Path
import random
import subprocess
import sys
from zipfile import ZipFile

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "02_near_duplicates.py"


def sample_image(seed):
    random_source = random.Random(seed)
    return Image.frombytes("L", (96, 96), random_source.randbytes(96 * 96))


def run_script(tmp_path, rows, *, threshold=6):
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "source", "path", "media", "letter"])
        writer.writerows(rows)

    output = tmp_path / "near_dups.csv"
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--manifest", str(manifest),
            "--kaggle", str(tmp_path), "--zenodo", str(tmp_path / "frames.zip"),
            "--output", str(output), "--threshold", str(threshold),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote" in result.stdout
    with output.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["sample_id", "group_id"]
        groups = list(reader)
    assert [row["sample_id"] for row in groups] == [row[0] for row in rows]
    return {row["sample_id"]: row["group_id"] for row in groups}


def test_resized_copy_shares_group_but_distinct_image_and_video_are_singletons(tmp_path):
    image = sample_image(1)
    image.save(tmp_path / "original.png")
    image.resize((192, 192)).save(tmp_path / "resized.png")
    sample_image(2).save(tmp_path / "different.png")

    groups = run_script(tmp_path, [
        ("a", "kaggle", "original.png", "image", "Ə"),
        ("b", "kaggle", "resized.png", "image", "Ə"),
        ("c", "kaggle", "different.png", "image", "Ə"),
        ("video", "kaggle", "clip.mp4", "video", "Ç"),
    ])

    assert groups == {"a": "a", "b": "a", "c": "c", "video": "video"}


def test_adjacent_dynamic_zip_frames_group_even_when_their_hashes_differ(tmp_path):
    with ZipFile(tmp_path / "frames.zip", "w") as archive:
        for number in (10, 11, 20):
            with BytesIO() as stream:
                sample_image(number).save(stream, format="PNG")
                archive.writestr(f"D/D_{number}.png", stream.getvalue())

    groups = run_script(tmp_path, [
        ("frame-10", "azslfs", "D/D_10.png", "image", "D"),
        ("frame-11", "azslfs", "D/D_11.png", "image", "D"),
        ("frame-20", "azslfs", "D/D_20.png", "image", "D"),
    ], threshold=0)

    assert groups == {"frame-10": "frame-10", "frame-11": "frame-10", "frame-20": "frame-20"}
