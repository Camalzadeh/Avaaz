
import numpy as np
import pandas as pd
import pytest

from avaaz.data.azsld import build_table
from avaaz.data.azsld_sequences import (
    build_azsld_splits,
    build_sentence_splits,
    slice_recording,
    write_azsld_splits,
)
from avaaz.labels import LABEL_ID


def make_annotations(n_sentences=12):
    rows = []

    for sentence in range(1, n_sentences + 1):
        recording_id = f"azsld-{sentence}-recording"
        rows.append(
            {
                "sample_id": f"{recording_id}-00",
                "recording_id": recording_id,
                "sentence": sentence,
                "letter": "A",
                "label": LABEL_ID["A"],
                "start": 1,
                "end": 3,
            }
        )

    return pd.DataFrame(rows)


def test_slice_recording_uses_inclusive_end():
    xyz = np.arange(10 * 2 * 21 * 3, dtype=np.float32).reshape(
        10, 2, 21, 3
    )
    present = np.ones((10, 2), dtype=bool)
    score = np.ones((10, 2), dtype=np.float32)

    clip_xyz, clip_present, clip_score = slice_recording(
        xyz, present, score, 2, 5
    )

    assert clip_xyz.shape == (4, 2, 21, 3)
    assert clip_present.shape == (4, 2)
    assert clip_score.shape == (4, 2)

    np.testing.assert_array_equal(clip_xyz, xyz[2:6])
    np.testing.assert_array_equal(clip_present, present[2:6])
    np.testing.assert_array_equal(clip_score, score[2:6])


def test_slice_recording_rejects_out_of_bounds_range():
    xyz = np.zeros((5, 2, 21, 3), dtype=np.float32)
    present = np.zeros((5, 2), dtype=bool)
    score = np.zeros((5, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="Invalid frame range"):
        slice_recording(xyz, present, score, 2, 5)


def test_sentence_split_has_no_leakage_and_keeps_test_minimum():
    annotations = make_annotations(12)

    first = build_sentence_splits(annotations, seed=42)
    second = build_sentence_splits(annotations, seed=42)

    pd.testing.assert_frame_equal(first, second)

    merged = annotations.merge(first, on="sample_id", validate="one_to_one")

    assert (merged.groupby("sentence")["split"].nunique() == 1).all()

    test_a_count = (
        (merged["letter"] == "A") & (merged["split"] == "test")
    ).sum()
    assert test_a_count >= 3

    assert list(first.columns) == ["sample_id", "split"]
    assert set(first["split"]).issubset({"train", "val", "test"})


def test_split_requires_at_least_two_sentences():
    annotations = make_annotations(1)

    with pytest.raises(ValueError, match="At least two"):
        build_sentence_splits(annotations)


def test_missing_landmark_file_is_reported(tmp_path):
    annotations = make_annotations(2)

    with pytest.raises(FileNotFoundError, match="Landmark file not found"):
        build_azsld_splits(annotations, tmp_path)


def test_mini_dataset_end_to_end(mini_raw, tmp_path):
    errors = []
    annotations = build_table(mini_raw.sentences, errors=errors)

    landmark_dir = tmp_path / "landmarks" / "azsld"
    landmark_dir.mkdir(parents=True)

    # Synthetic landmark arrays: no real video or landmark extraction.
    for recording_id, rows in annotations.groupby("recording_id"):
        n_frames = int(rows["end"].max()) + 1

        np.savez_compressed(
            landmark_dir / f"{recording_id}.npz",
            xyz=np.zeros((n_frames, 2, 21, 3), dtype=np.float32),
            present=np.zeros((n_frames, 2), dtype=bool),
            score=np.zeros((n_frames, 2), dtype=np.float32),
            fps=np.asarray(30.0, dtype=np.float32),
        )

    splits = build_azsld_splits(
        annotations,
        landmark_dir,
        seed=42,
    )

    output = write_azsld_splits(
        splits,
        tmp_path / "splits" / "azsld.csv",
    )

    saved = pd.read_csv(output, dtype={"sample_id": str})

    assert output.is_file()
    assert list(saved.columns) == ["sample_id", "split"]
    assert len(saved) == len(annotations)
    assert saved["sample_id"].is_unique
    assert set(saved["split"]).issubset({"train", "val", "test"})

    merged = annotations.merge(saved, on="sample_id", validate="one_to_one")
    assert (merged.groupby("sentence")["split"].nunique() == 1).all()
