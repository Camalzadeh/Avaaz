import pandas as pd

from avaaz.data.data_card import build_data_card
from avaaz.data.splits import SPLIT_RATIOS, allowed_deviation
from avaaz.labels import DYNAMIC, LETTERS, STATIC
from fixtures.mini import AZSLFS_DYNAMIC_FRAMES, AZSLFS_STATIC_PER_LETTER, KAGGLE_PER_LETTER


def test_manifest_reads_every_mini_file(mini_pipeline):
    manifest = pd.read_csv(mini_pipeline.manifest, dtype={"sample_id": str})

    assert mini_pipeline.manifest_errors == []
    assert manifest["sample_id"].is_unique
    assert set(manifest["letter"]) == set(LETTERS)
    kaggle = manifest[manifest["source"] == "kaggle"]
    zenodo = manifest[manifest["source"] == "azslfs"]
    assert len(kaggle) == len(LETTERS) * KAGGLE_PER_LETTER + 1
    assert (kaggle.loc[kaggle["letter"].isin(DYNAMIC), "media"] == "video").all()
    assert (kaggle.loc[kaggle["media"] == "video", "n_frames"] > 1).all()
    assert len(zenodo) == len(STATIC) * AZSLFS_STATIC_PER_LETTER + len(DYNAMIC) * AZSLFS_DYNAMIC_FRAMES


def test_near_duplicates_group_copies_and_dynamic_blocks(mini_pipeline):
    groups = pd.read_csv(mini_pipeline.near_dups, dtype=str).set_index("sample_id")["group_id"]
    manifest = pd.read_csv(mini_pipeline.manifest, dtype={"sample_id": str})

    first, second = mini_pipeline.raw.near_duplicate_pair
    assert groups[first] == groups[second]
    dynamic = manifest[(manifest["source"] == "azslfs") & manifest["letter"].isin(DYNAMIC)]
    sizes = dynamic.assign(group=dynamic["sample_id"].map(groups)).groupby(["letter", "group"]).size()
    assert sizes.groupby("letter").size().eq(20).all()
    static = manifest[(manifest["source"] == "azslfs") & manifest["letter"].isin(STATIC)]
    assert static["sample_id"].map(groups).is_unique


def test_splits_follow_the_contract(mini_pipeline):
    manifest = pd.read_csv(mini_pipeline.manifest, dtype={"sample_id": str})
    groups = pd.read_csv(mini_pipeline.near_dups, dtype=str)
    splits = pd.concat(
        [pd.read_csv(mini_pipeline.splits / f"{source}.csv", dtype=str) for source in ("kaggle", "azslfs")],
        ignore_index=True,
    )

    assert splits["sample_id"].is_unique
    assert set(splits["sample_id"]) == set(manifest["sample_id"])
    joined = manifest.merge(splits, on="sample_id").merge(groups, on="sample_id")
    assert joined.groupby("group_id")["split"].nunique().max() == 1
    for _, part in joined.groupby(["source", "letter"]):
        shares = part["split"].value_counts(normalize=True)
        allowed = allowed_deviation(len(part)) + 1e-9
        for split, target in SPLIT_RATIOS.items():
            assert abs(shares.get(split, 0.0) - target) <= allowed


def test_data_card_builds_on_mini_data(mini_pipeline, tmp_path):
    processed = mini_pipeline.manifest.parent
    card = build_data_card(processed, mini_pipeline.splits, tmp_path / "docs" / "data_card.md", tmp_path / "figures")

    text = card.read_text(encoding="utf-8")
    assert "| Kaggle AzSL |" in text
    assert (tmp_path / "figures" / "data_letter_counts.png").exists()
