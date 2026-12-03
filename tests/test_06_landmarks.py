import csv
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
from contextlib import nullcontext

import numpy as np
import pytest

from avaaz.data.landmarks import (
    normalize_landmarks,
    pack_frame,
    resample_landmarks,
    save_landmarks,
)


ROOT = Path(__file__).resolve().parents[1]


def assert_archive(path, *, image):
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"xyz", "present", "score", "fps"}
        xyz, present, score, fps = (data[key] for key in ("xyz", "present", "score", "fps"))
        assert xyz.shape == (len(xyz), 2, 21, 3)
        assert len(xyz) >= 1
        assert present.shape == score.shape == (len(xyz), 2)
        assert fps.shape == ()
        assert xyz.dtype == score.dtype == fps.dtype == np.float32
        assert present.dtype == np.bool_
        if image:
            assert len(xyz) == 1
            assert fps == 0
        else:
            assert fps > 0
        assert np.isfinite(xyz).all()
        assert np.isfinite(score).all()
        assert np.isfinite(fps)
        assert np.all(xyz[~present] == 0)
        assert np.all(score[~present] == 0)
        assert np.allclose(normalize_landmarks(xyz, present)[..., 0, :], 0)


def test_right_hand_uses_right_slot_and_raw_coordinates_are_saved(tmp_path):
    points = [SimpleNamespace(x=0.25 + index / 100, y=0.5, z=0.1) for index in range(21)]
    result = SimpleNamespace(
        hand_landmarks=[points],
        handedness=[[SimpleNamespace(category_name="Right", score=0.9)]],
    )
    xyz, present, score = pack_frame(result)
    np.testing.assert_array_equal(present, [False, True])
    np.testing.assert_allclose(xyz[1, 0], [0.25, 0.5, 0.1])
    normalized = normalize_landmarks(xyz, present)
    np.testing.assert_allclose(normalized[1, -1], [1, 0, 0])
    path = tmp_path / "sample.npz"
    save_landmarks(path, xyz[None], present[None], score[None], np.float32(0))
    assert_archive(path, image=True)
    with np.load(path) as data:
        np.testing.assert_array_equal(data["xyz"][0], xyz)


def test_missing_hands_and_resampling_keep_arrays_aligned():
    xyz, present, score = pack_frame(SimpleNamespace(hand_landmarks=[], handedness=[]))
    assert not xyz.any()
    assert not present.any()
    assert not score.any()

    frames = np.stack([xyz, np.ones_like(xyz), xyz, np.full_like(xyz, 3), xyz])
    masks = np.array([[False, False], [True, True], [False, False], [True, True], [False, False]])
    scores = masks.astype(np.float32)
    sampled = resample_landmarks(frames, masks, scores, fps=25, length=3)
    for array, expected in zip(sampled, (frames, masks, scores), strict=True):
        np.testing.assert_array_equal(array, expected[[0, 2, 4]])
    still = resample_landmarks(frames[:1], masks[:1], scores[:1], fps=0, length=8)
    assert still[0].shape == (1, 2, 21, 3)


def test_script_reads_disk_zip_and_video_manifest_rows(tmp_path):
    spec = importlib.util.spec_from_file_location("task06", ROOT / "scripts/06_landmarks.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "source", "path", "media", "fps"])
        writer.writerows([
            ("kaggle-00-1", "kaggle", "A.jpg", "image", ""),
            ("azslfs-00-1", "azslfs", "A/A.jpg", "image", ""),
            ("kaggle-03-1", "kaggle", "clip.mp4", "video", "25"),
        ])
    (tmp_path / "A.jpg").write_bytes(b"disk image")
    with ZipFile(tmp_path / "frames.zip", "w") as archive:
        archive.writestr("A/A.jpg", b"zip image")
    model = tmp_path / "hand_landmarker.task"
    model.touch()
    output = tmp_path / "out"
    args = [
        "06_landmarks.py", "--manifest", str(manifest), "--kaggle", str(tmp_path),
        "--zenodo", str(tmp_path / "frames.zip"), "--model", str(model),
        "--output", str(output), "--limit", "3",
    ]

    def fake_arrays(count, fps):
        return (
            np.zeros((count, 2, 21, 3), dtype=np.float32),
            np.zeros((count, 2), dtype=bool),
            np.zeros((count, 2), dtype=np.float32),
            np.float32(fps),
        )

    with (
        patch.object(sys, "argv", args),
        patch.object(script, "make_landmarker", return_value=nullcontext(None)),
        patch.object(script, "extract_image", return_value=fake_arrays(1, 0)) as image,
        patch.object(script, "extract_video", return_value=fake_arrays(3, 25)) as video,
    ):
        script.main()
    assert {call.args[1] for call in image.call_args_list} == {b"disk image", b"zip image"}
    video.assert_called_once_with(None, tmp_path / "clip.mp4", 25)
    assert_archive(output / "kaggle/kaggle-00-1.npz", image=True)
    assert_archive(output / "azslfs/azslfs-00-1.npz", image=True)
    assert_archive(output / "kaggle/kaggle-03-1.npz", image=False)


@pytest.mark.data
def test_real_pilot_archives_match_manifest():
    manifest = ROOT / "data/processed/manifest.csv"
    archives = [
        path for source in ("kaggle", "azslfs")
        for path in (ROOT / "data/landmarks" / source).glob("*.npz")
    ]
    if not manifest.is_file() or not archives:
        pytest.skip("Run the landmark pilot with real data first")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    for path in archives:
        row = rows[path.stem]
        assert row["source"] == path.parent.name
        assert_archive(path, image=row["media"] == "image")
