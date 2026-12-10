import numpy as np
import pandas as pd
import pytest

from avaaz.data.azsld_sequences import build_sentence_splits
from avaaz.labels import LABEL_ID
from avaaz.data.azsld_sequences import build_azsld_splits, find_unavailable_recordings

# sentence -> {letter: clip count}; A and B have 10 clips each (eligible)
SENTENCES = {
    1: {"A": 2, "B": 4},
    2: {"A": 6, "B": 2},
    3: {"A": 2, "B": 4},
}


def _clip_rows(sentence, counts):
    rows = []
    for letter, n_clips in counts.items():
        for k in range(n_clips):
            rows.append(
                {
                    "sample_id": f"s{sentence}-{letter}-{k:02d}",
                    "recording_id": f"rec{sentence}",
                    "sentence": sentence,
                    "letter": letter,
                    "label": LABEL_ID[letter],
                    "start": len(rows),
                    "end": len(rows),
                }
            )
    return rows


@pytest.mark.parametrize("seed", range(6))
def test_split_survives_letters_over_quota(seed):
    annotations = pd.DataFrame(
        [row for s, counts in SENTENCES.items() for row in _clip_rows(s, counts)]
    )

    splits = build_sentence_splits(annotations, seed=seed)

    merged = annotations.merge(splits, on="sample_id", validate="one_to_one")
    assert len(merged) == len(annotations)
    # no sentence is split across two parts
    assert (merged.groupby("sentence")["split"].nunique() == 1).all()
    test = merged[merged["split"] == "test"]
    assert (test["letter"] == "A").sum() >= 3
    assert (test["letter"] == "B").sum() >= 3

def _recording_rows(sentence):
    return [
        {
            "sample_id": f"s{sentence}-{k}",
            "recording_id": f"rec{sentence}",
            "sentence": sentence,
            "letter": "A",
            "label": LABEL_ID["A"],
            "start": k * 4,
            "end": k * 4 + 1,
        }
        for k in range(2)
    ]


def _write_npz(directory, recording_id, n_frames=10):
    np.savez(
        directory / f"{recording_id}.npz",
        xyz=np.zeros((n_frames, 2, 21, 3), dtype=np.float32),
        present=np.ones((n_frames, 2), dtype=bool),
        score=np.ones((n_frames, 2), dtype=np.float32),
        fps=np.array(30.0),
    )


def _mini_annotations():
    return pd.DataFrame([row for s in (1, 2, 3, 4) for row in _recording_rows(s)])


def test_missing_npz_recording_is_skipped(tmp_path):
    annotations = _mini_annotations()
    for recording_id in ("rec1", "rec3", "rec4"):  # rec2.npz is missing
        _write_npz(tmp_path, recording_id)

    assert find_unavailable_recordings(annotations, tmp_path) == ["rec2"]

    splits = build_azsld_splits(annotations, tmp_path, seed=0)

    assert len(splits) == 6
    assert not splits["sample_id"].str.startswith("s2-").any()


def test_report_keep_false_recording_is_skipped(tmp_path):
    annotations = _mini_annotations()
    for recording_id in ("rec1", "rec2", "rec3", "rec4"):
        _write_npz(tmp_path, recording_id)
    report = pd.DataFrame(
        {
            "sample_id": ["rec3", "rec4"],
            "keep": [False, True],
            "reason": ["few_hands", ""],
        }
    )

    assert find_unavailable_recordings(annotations, tmp_path, report) == ["rec3"]

    splits = build_azsld_splits(annotations, tmp_path, seed=0, report=report)

    assert not splits["sample_id"].str.startswith("s3-").any()