import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from avaaz.labels import LETTERS, LABEL_ID
from avaaz.data.manifest import (
    COLUMNS,
    fix_letter,
    image_metadata,
    build_manifest,
)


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
    assert image_metadata(encoded.tobytes()) == (
        200, 100, 1, None
    )


def test_build_manifest(tmp_path):
    kaggle = tmp_path / "kaggle"
    folder = kaggle / "A"
    folder.mkdir(parents=True)

    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert cv2.imwrite(str(folder / "A1.jpg"), image)

    success, encoded = cv2.imencode(".jpg", image)
    assert success

    zenodo = tmp_path / "zenodo.zip"

    with zipfile.ZipFile(zenodo, "w") as archive:
        archive.writestr("B/B1.jpg", encoded.tobytes())

    output = tmp_path / "manifest.csv"

    result = build_manifest(
        kaggle, zenodo, output, tmp_path
    )

    assert output.exists()
    assert len(result) == 2
    assert list(result.columns) == COLUMNS
    assert result["sample_id"].is_unique

    assert set(result["sample_id"]) == {
        "kaggle-00-1",
        "azslfs-01-1",
    }

    assert set(result["letter"]) == {"A", "B"}


MANIFEST = Path("data/processed/manifest.csv")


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
