import csv
from pathlib import Path
import runpy
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest

from avaaz.data.landmark_cleaning import clean_landmarks


ROOT = Path(__file__).resolve().parents[1]


def track(values, confidence):
    values = np.asarray(values, dtype=np.float32)
    xyz = np.zeros((len(values), 2, 21, 3), dtype=np.float32)
    xyz[:, 0, :, 0] = values[:, None]
    present = np.zeros((len(values), 2), dtype=bool)
    present[:, 0] = True
    score = np.zeros((len(values), 2), dtype=np.float32)
    score[:, 0] = confidence
    return xyz, present, score


def test_interpolates_only_bounded_gaps_without_changing_frame_indices():
    result = clean_landmarks(*track([9, 1, 9, 9, 4, 9], [0, 0.9, 0.4, 0, 0.5, 0]), video=True)
    np.testing.assert_allclose(result.xyz[:, 0, 0, 0], [0, 1, 2, 3, 4, 0])
    assert result.present[:, 0].tolist() == [False, True, True, True, True, False]
    assert not result.present[:, 1].any()
    assert result.score[2, 0] == 0
    assert result.hand_ratio == 2 / 6
    assert not result.reason


def test_drops_low_coverage_and_keeps_exactly_twenty_percent():
    assert clean_landmarks(*track(range(6), [0.9, 0, 0, 0, 0, 0]), video=True).reason == "low_hand_ratio"
    assert not clean_landmarks(*track(range(5), [0.9, 0, 0, 0, 0]), video=True).reason
    xyz, _, score = track([1], [0])
    result = clean_landmarks(xyz, np.zeros((1, 2), dtype=bool), score, video=False)
    assert result.reason == "no_hand"


def test_one_archive_per_kept_sample_and_one_report_row_per_id(tmp_path):
    script = runpy.run_path(str(ROOT / "scripts/07_landmarks_all.py"))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_id,source,path,media,fps\n"
        "kaggle-00-1,kaggle,A.jpg,image,\n"
        "azslfs-00-1,azslfs,A/A.jpg,image,\n"
        "kaggle-00-2,kaggle,missing.jpg,image,\n", encoding="utf-8",
    )
    annotations = tmp_path / "letters.csv"
    annotations.write_text("recording_id,video\nazsld-01-1,01/Cam1/a.mp4\nazsld-01-1,01/Cam1/a.mp4\n")
    (tmp_path / "A.jpg").write_bytes(b"keep")
    samples = script["load_samples"](manifest, annotations)
    with ZipFile(tmp_path / "fs.zip", "w") as archive:
        archive.writestr("A/A.jpg", b"drop")
    with ZipFile(tmp_path / "sentences.zip", "w") as archive:
        archive.writestr("01/Cam1/a.mp4", b"video")

    def fake_image(_, raw):
        xyz, present, score = track([1], [0.9])
        return xyz, present & (raw == b"keep"), score, np.float32(0)

    def fake_video(_, path, fps):
        assert path.read_bytes() == b"video"
        return *track([1, 9, 3], [0.9, 0.1, 0.9]), np.float32(25)

    output = tmp_path / "out"
    report = tmp_path / "report.csv"
    with (
        ZipFile(tmp_path / "fs.zip") as fs,
        ZipFile(tmp_path / "sentences.zip") as sentences,
        patch.dict(script["extract_sample"].__globals__,
                   extract_image=fake_image, extract_video=fake_video),
    ):
        rows = script["process_samples"](
            samples, None, tmp_path, {"azslfs": fs, "azsld": sentences}, output
        )
        assert script["write_report"](report, rows) == (4, 2)

    with report.open() as stream:
        entries = list(csv.DictReader(stream))
    assert [row["reason"] for row in entries] == ["", "no_hand", "read_error", ""]
    assert {p.stem for p in output.glob("*/*.npz")} == {"kaggle-00-1", "azsld-01-1"}
    with np.load(output / "azsld/azsld-01-1.npz") as result:
        assert result["xyz"].shape == (3, 2, 21, 3)
        assert result["xyz"][1, 0, 0, 0] == 2


@pytest.mark.data
def test_real_report_matches_manifest_recordings_and_archives():
    processed = ROOT / "data/processed"
    report = processed / "landmark_report.csv"
    if not report.is_file():
        pytest.skip("Run Task 7 before checking its real outputs")
    script = runpy.run_path(str(ROOT / "scripts/07_landmarks_all.py"))
    samples = script["load_samples"](processed / "manifest.csv", processed / "azsld_letters.csv")
    sources = {sample.sample_id: sample.source for sample in samples}
    with report.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == script["REPORT_COLUMNS"]
        rows = list(reader)
    assert len(rows) == len(sources)
    assert {row["sample_id"] for row in rows} == sources.keys()
    for row in rows:
        sample_id = row["sample_id"]
        path = ROOT / "data/landmarks" / sources[sample_id] / f"{sample_id}.npz"
        kept = row["keep"] == "True"
        assert kept == path.is_file()
        assert 0 <= float(row["hand_ratio"]) <= 1
        assert bool(row["reason"]) != kept
        if kept:
            with np.load(path, allow_pickle=False) as data:
                assert data["xyz"].shape == (int(row["n_frames"]), 2, 21, 3)
                assert not data["xyz"][~data["present"]].any()


def test_skip_existing_reuses_archive_and_preserves_report(tmp_path):
    script = runpy.run_path(str(ROOT / "scripts/07_landmarks_all.py"))
    sample = script["Sample"]("kaggle-03-1", "kaggle", "clip.mp4", "video")

    def fake_extract(*args):
        return *track([1, 0, 3], [0.9, 0, 0.9]), np.float32(25)

    args = ([sample], None, tmp_path, {}, tmp_path)
    globals_ = script["process_samples"].__globals__
    with patch.dict(globals_, extract_sample=fake_extract):
        expected = list(script["process_samples"](*args))
    with patch.dict(globals_, extract_sample=lambda *_: pytest.fail("Archive was reprocessed")):
        assert list(script["process_samples"](*args, skip_existing=True)) == expected

    (tmp_path / "kaggle/kaggle-03-1.npz").write_bytes(b"partial")
    with patch.dict(globals_, extract_sample=fake_extract):
        assert list(script["process_samples"](*args, skip_existing=True)) == expected


def test_three_shard_reports_merge_to_the_unsharded_report(tmp_path):
    script = runpy.run_path(str(ROOT / "scripts/07_landmarks_all.py"))
    samples = [script["Sample"](str(i), "kaggle", f"{i}.jpg", "image") for i in range(8)]
    canonical = tmp_path / "landmark_report.csv"

    def fake_extract(landmarker, sample, kaggle, archives):
        xyz, present, score = track([1], [0.9])
        return xyz, present & (int(sample.sample_id) % 2 == 0), score, np.float32(0)

    def process(subset):
        return script["process_samples"](subset, None, tmp_path, {}, tmp_path / "out")

    ids = []
    with patch.dict(script["process_samples"].__globals__, extract_sample=fake_extract):
        script["write_report"](tmp_path / "unsharded.csv", process(samples))
        for index in range(3):
            shard = script["shard_report"](canonical, index, 3)
            rows = list(process(samples[index::3]))
            ids.extend(row[0] for row in rows)
            script["write_report"](shard, rows)
    assert sorted(ids) == sorted(sample.sample_id for sample in samples)
    assert script["merge_reports"](canonical, samples, 3) == (8, 4)
    assert canonical.read_bytes() == (tmp_path / "unsharded.csv").read_bytes()
