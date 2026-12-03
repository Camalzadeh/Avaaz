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


def run_script(tmp_path, rows, *, threshold=6, frame_blocks=20):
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
            "--frame-blocks", str(frame_blocks),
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


def test_dynamic_zip_frames_are_grouped_in_contiguous_blocks(tmp_path):
    numbers = (10, 18, 25, 40, 47, 90)
    with ZipFile(tmp_path / "frames.zip", "w") as archive:
        for number in numbers:
            with BytesIO() as stream:
                sample_image(number).save(stream, format="PNG")
                archive.writestr(f"D/D_{number}.png", stream.getvalue())

    groups = run_script(tmp_path, [
        (f"frame-{number}", "azslfs", f"D/D_{number}.png", "image", "D") for number in numbers
    ], threshold=0, frame_blocks=3)

    assert groups == {
        "frame-10": "frame-10", "frame-18": "frame-10",
        "frame-25": "frame-25", "frame-40": "frame-25",
        "frame-47": "frame-47", "frame-90": "frame-47",
    }


def test_static_zip_frames_are_not_block_grouped(tmp_path):
    with ZipFile(tmp_path / "frames.zip", "w") as archive:
        for number in (1, 2):
            with BytesIO() as stream:
                sample_image(number).save(stream, format="PNG")
                archive.writestr(f"A/A_{number}.png", stream.getvalue())

    groups = run_script(tmp_path, [
        ("a-1", "azslfs", "A/A_1.png", "image", "A"),
        ("a-2", "azslfs", "A/A_2.png", "image", "A"),
    ], threshold=0, frame_blocks=1)

    assert groups == {"a-1": "a-1", "a-2": "a-2"}
