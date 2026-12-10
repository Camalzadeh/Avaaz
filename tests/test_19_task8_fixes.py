import numpy as np
import pandas as pd
import pytest

from avaaz.data.azsld_sequences import build_sentence_splits
from avaaz.labels import LABEL_ID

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