import json
import zipfile

import pandas as pd
import pytest

from avaaz.data.azsld import COLUMNS, align_tags, build_table, spelled_words
from avaaz.labels import LETTERS
from avaaz.paths import PROCESSED

OUTPUT = PROCESSED / "azsld_letters.csv"


def _annotation(tags, frames=100):
    return json.dumps({"size": {"height": 960, "width": 1280}, "framesCount": frames, "tags": tags})


def _fake_zip(tmp_path):
    path = tmp_path / "sentences.zip"
    tags = [
        {"name": "S", "frameRange": [5, 10]},
        {"name": "A", "frameRange": [12, 15]},
        {"name": "METRO", "frameRange": [20, 30]},
        {"name": "1", "frameRange": [40, 41]},
        {"name": ".", "frameRange": [50, 51]},
        {"name": "X"},
        {"name": "T", "frameRange": [90, 120]},
    ]
    cedilla = [{"name": "İ", "frameRange": [1, 3]}, {"name": "C", "frameRange": [5, 9]}]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("sentence_list.csv", "id,sentence\n1,Mən S-A yazıram\n2,Salam dünya\n3,Sən İ-Ç gör\n")
        archive.writestr("S/1/Cam1/rec 1.mp4", b"x")
        archive.writestr("S/1/Cam2/rec 1.mp4", b"x")
        archive.writestr("S/1/Cam2/rec2.mp4", b"x")  # rec2 has only Cam2
        archive.writestr("S/1/ann/rec 1.mp4.json", _annotation(tags))
        archive.writestr("S/1/ann/rec2.mp4.json", _annotation(tags))
        archive.writestr("S/2/Cam1/rec3.mp4", b"x")
        archive.writestr("S/2/ann/rec3.mp4.json", _annotation(tags))
        archive.writestr("S/3/Cam1/rec4.mp4", b"x")
        archive.writestr("S/3/ann/rec4.mp4.json", _annotation(cedilla))
    return path


def test_spelled_words_only_hyphenated():
    assert spelled_words("Mən S-A-H-İ-L, gedirəm.") == ["S-A-H-İ-L"]
    assert spelled_words("Salam dünya") == []


def test_align_tags_handles_substituted_letter():
    expected = [("İÇ", 0, "İ"), ("İÇ", 1, "Ç")]
    assert align_tags(["İ", "C"], expected) == [("İÇ", 0), ("İÇ", 1)]


def test_build_table_on_fake_zip(tmp_path):
    errors = []
    table = build_table(_fake_zip(tmp_path), errors)

    assert list(table.columns) == COLUMNS
    assert set(table["sentence"]) == {1, 3}  # sentence 2 has no fingerspelling
    assert table["sample_id"].is_unique
    assert (table["start"] <= table["end"]).all()

    first = table[table["recording_id"] == "azsld-1-rec_1"]
    assert first["letter"].tolist() == ["S", "A"]
    assert first["position"].tolist() == [0, 1]
    assert first["word"].eq("SA").all()
    assert first["sample_id"].tolist() == ["azsld-1-rec_1-00", "azsld-1-rec_1-01"]
    assert table.groupby("recording_id")["cam"].first().to_dict() == {
        "azsld-1-rec_1": "Cam1", "azsld-1-rec2": "Cam2", "azsld-3-rec4": "Cam1",
    }
    assert first["video"].iloc[0] == "S/1/Cam1/rec 1.mp4"

    cedilla = table[table["recording_id"] == "azsld-3-rec4"]
    assert cedilla["word"].eq("İÇ").all() and cedilla["position"].tolist() == [0, 1]

    reasons = {reason.split(" ")[0] for _, reason in errors}
    assert reasons == {"not", "missing", "bad"}  # "not a letter", "missing frameRange", "bad frameRange"


@pytest.mark.data
@pytest.mark.skipif(not OUTPUT.exists(), reason="azsld_letters.csv not built yet")
def test_real_azsld_letters():
    table = pd.read_csv(OUTPUT)
    assert list(table.columns) == COLUMNS
    assert table["sentence"].nunique() == 55
    assert table["recording_id"].nunique() == 1121
    assert len(table) == 3125
    assert set(table["letter"]) <= set(LETTERS)
    assert table["sample_id"].is_unique
    assert (table["start"] >= 0).all() and (table["start"] <= table["end"]).all()
    assert (table["letter"] == "S").sum() == 346