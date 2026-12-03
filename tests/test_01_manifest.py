import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from avaaz.data.manifest import COLUMNS, build_manifest
from avaaz.data.media import MediaInfo, image_metadata, video_metadata
from avaaz.labels import LABEL_ID, LETTERS, fix_letter


def test_fix_letter():
    assert fix_letter("A") == "A"
    assert fix_letter("Ç") == "Ç"
    assert fix_letter("├ç") == "Ç"


def test_invalid_letter():
    with pytest.raises(ValueError):
        fix_letter("invalid")


def test_image_metadata():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)

    assert success
    assert image_metadata(encoded.tobytes()) == MediaInfo(200, 100, 1, None)


def test_build_manifest(tmp_path):
    kaggle = tmp_path / "datasets" / "kaggle"
    folder = kaggle / "A"
    folder.mkdir(parents=True)
    mojibake = "Ç".encode("utf-8").decode("cp437")
    mojibake_folder = kaggle / mojibake
    mojibake_folder.mkdir()

    image = np.zeros((100, 200, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    image_bytes = encoded.tobytes()
    (folder / "A1.jpg").write_bytes(image_bytes)
    (mojibake_folder / "Ç2.jpg").write_bytes(image_bytes)
    (folder / "A3.jpg").write_bytes(b"")

    zenodo = kaggle.parent / "zenodo.zip"
    with zipfile.ZipFile(zenodo, "w") as archive:
        archive.writestr("D/D_40234.jpg", image_bytes)
        archive.writestr("D/D_7.jpg", image_bytes)
        archive.writestr("D/D_8.jpg", b"bad image")

    output = tmp_path / "output" / "manifest.csv"
    errors = []
    result = build_manifest(kaggle, zenodo, output, errors=errors)

    assert output.exists()
    assert list(result.columns) == COLUMNS
    assert result["sample_id"].tolist() == [
        "azslfs-04-1",
        "azslfs-04-3",
        "kaggle-00-1",
        "kaggle-03-2",
    ]
    assert result["path"].tolist() == [
        "D/D_7.jpg",
        "D/D_40234.jpg",
        "A/A1.jpg",
        f"{mojibake}/Ç2.jpg",
    ]
    assert errors == [
        ("A/A3.jpg", "Empty image"),
        ("D/D_8.jpg", "Cannot decode image"),
    ]


def test_manifest_video(tmp_path):
    kaggle = tmp_path / "kaggle"
    folder = kaggle / "D"
    folder.mkdir(parents=True)
    video = folder / "D1.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (32, 24))
    try:
        assert writer.isOpened()
        for _ in range(4):
            writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    finally:
        writer.release()

    zenodo = tmp_path / "zenodo.zip"
    with zipfile.ZipFile(zenodo, "w"):
        pass

    row = build_manifest(kaggle, zenodo, tmp_path / "manifest.csv").iloc[0]
    assert row["width"] == 32
    assert row["height"] == 24
    assert row["n_frames"] == 4
    assert row["fps"] == pytest.approx(12.5)
    assert row["kind"] == "dynamic"
    assert row["media"] == "video"


MANIFEST = Path(__file__).resolve().parents[1] / "data/processed/manifest.csv"


@pytest.mark.data
@pytest.mark.skipif(
    not MANIFEST.exists(),
    reason="Manifest not generated yet",
)
def test_real_manifest():
    data = pd.read_csv(MANIFEST)

    assert list(data.columns) == COLUMNS
    assert data["sample_id"].is_unique
    assert set(data["letter"]) == set(LETTERS)

    kaggle = data[data["source"] == "kaggle"]
    zenodo = data[data["source"] == "azslfs"]

    assert len(kaggle) == 13492
    assert len(zenodo) == 7359

    assert len(kaggle[kaggle["media"] == "image"]) == 10948
    assert len(kaggle[kaggle["media"] == "video"]) == 2544

    assert (
        data["letter"].map(LABEL_ID) == data["label"]
    ).all()

    videos = data[data["media"] == "video"]

    assert (videos["n_frames"] > 1).all()
    assert (videos["fps"] > 0).all()
    assert (data["width"] > 0).all()
    assert (data["height"] > 0).all()


def test_video_metadata_reads_non_ascii_path(tmp_path):
    folder = tmp_path / "Ç"
    folder.mkdir()
    path = folder / "Ç1.mp4"
    writer = cv2.VideoWriter(str(tmp_path / "ascii.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    for value in range(5):
        writer.write(np.full((24, 32, 3), value * 40, dtype=np.uint8))
    writer.release()
    (tmp_path / "ascii.mp4").replace(path)

    info = video_metadata(path)

    assert (info.width, info.height, info.n_frames) == (32, 24, 5)
    assert info.fps > 0


def test_zenodo_ids_do_not_collide_for_uuid_names(tmp_path):
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image_bytes = cv2.imencode(".jpg", image)[1].tobytes()
    kaggle = tmp_path / "kaggle"
    (kaggle / "A").mkdir(parents=True)
    (kaggle / "A" / "A1.jpg").write_bytes(image_bytes)
    zenodo = tmp_path / "zenodo.zip"
    with zipfile.ZipFile(zenodo, "w") as archive:
        archive.writestr("C/ID--1--__aaaa-0033.jpg", image_bytes)
        archive.writestr("C/C33.jpg", image_bytes)
        archive.writestr("C/ID--2--__bbbb-0033.jpg", image_bytes)

    result = build_manifest(kaggle, zenodo, tmp_path / "manifest.csv")

    zenodo_ids = result.loc[result["source"] == "azslfs", "sample_id"].tolist()
    assert zenodo_ids == ["azslfs-02-1", "azslfs-02-2", "azslfs-02-3"]
