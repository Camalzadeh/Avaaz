from pathlib import Path

import pandas as pd
import pytest

from avaaz.data.data_card import build_data_card, joined, letter_rows, letter_split_counts, load_inputs

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "docs" / "data_card.md"
SPLITS_DIR = ROOT / "data" / "splits"
PROCESSED = ROOT / "data" / "processed"


def write_fake_data(tmp_path):
    processed = tmp_path / "processed"
    splits = tmp_path / "splits"
    processed.mkdir()
    splits.mkdir()
    rows = [
        ("kaggle-00-1", "kaggle", "A", 0, "image", 100, 80, 1, None, "train", "g1"),
        ("kaggle-00-2", "kaggle", "A", 0, "image", 100, 80, 1, None, "train", "g1"),
        ("kaggle-00-3", "kaggle", "A", 0, "image", 100, 80, 1, None, "test", "g3"),
        ("kaggle-04-1", "kaggle", "D", 4, "video", 1280, 720, 59, 30.0, "val", "g4"),
        ("azslfs-00-1", "azslfs", "A", 0, "image", 640, 480, 1, None, "train", "g5"),
        ("azslfs-04-1", "azslfs", "D", 4, "image", 640, 480, 1, None, "test", "g6"),
    ]
    frame = pd.DataFrame(rows, columns=[
        "sample_id", "source", "letter", "label", "media", "width", "height", "n_frames", "fps", "split", "group_id",
    ])
    frame.assign(path="x", kind="static").drop(columns=["split", "group_id"]).to_csv(processed / "manifest.csv", index=False)
    frame[["sample_id", "group_id"]].to_csv(processed / "near_dups.csv", index=False)
    for source in ("kaggle", "azslfs"):
        frame.loc[frame["source"] == source, ["sample_id", "split"]].to_csv(splits / f"{source}.csv", index=False)
    return processed, splits


def test_card_counts_match_the_split_files(tmp_path):
    processed, splits = write_fake_data(tmp_path)
    card = tmp_path / "docs" / "data_card.md"
    figures = tmp_path / "report" / "figures"

    build_data_card(processed, splits, card, figures)

    text = card.read_text(encoding="utf-8")
    assert "| A | 2 | 0 | 1 | 3 | 1 | 0 | 0 | 1 |" in text
    assert "| D | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 1 |" in text
    assert "| Kaggle AzSL | 4 | 3 | 1 | 2 | 1 | 1 | 2 |" in text
    assert "| Kaggle AzSL | 3 | 1 | 2 | 2 |" in text
    assert "](../report/figures/data_letter_counts.png)" in text
    assert (figures / "data_letter_counts.png").stat().st_size > 0
    assert (figures / "data_video_lengths.png").stat().st_size > 0
    assert "has not run yet" in text


def test_sample_without_split_is_rejected(tmp_path):
    processed, splits = write_fake_data(tmp_path)
    table = pd.read_csv(splits / "kaggle.csv")
    table.iloc[1:].to_csv(splits / "kaggle.csv", index=False)

    with pytest.raises(ValueError, match="without a split"):
        build_data_card(processed, splits, tmp_path / "card.md", tmp_path / "figures")


@pytest.mark.data
@pytest.mark.skipif(not CARD.exists() or not (SPLITS_DIR / "kaggle.csv").exists(), reason="data card not built yet")
def test_real_card_matches_current_splits():
    text = CARD.read_text(encoding="utf-8")
    counts = letter_split_counts(joined(load_inputs(PROCESSED, SPLITS_DIR)))
    for row in letter_rows(counts):
        assert row in text
    assert (ROOT / "report" / "figures" / "data_letter_counts.png").exists()
