from pathlib import Path

import pandas as pd
import pytest

from avaaz.data.splits import OUTPUT_FILES, SPLIT_RATIOS, allowed_deviation, build_splits, write_splits
from avaaz.labels import LABEL_ID


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/processed/manifest.csv"
NEAR_DUPS = ROOT / "data/processed/near_dups.csv"
KAGGLE_SPLIT = ROOT / "data/splits/kaggle.csv"
AZSLFS_SPLIT = ROOT / "data/splits/azslfs.csv"


def make_fake_inputs():
    manifest_rows = []
    group_rows = []
    for letter in ("A", "Ç"):
        label = LABEL_ID[letter]
        for number in range(20):
            group_id = f"group-{label}-{number:02d}"
            for source in OUTPUT_FILES:
                sample_id = f"{source}-{label:02d}-{number:02d}"
                manifest_rows.append({
                    "sample_id": sample_id,
                    "source": source,
                    "letter": letter,
                    "label": label,
                })
                group_rows.append({"sample_id": sample_id, "group_id": group_id})
    return pd.DataFrame(manifest_rows), pd.DataFrame(group_rows)


def assert_ratios(split_table, manifest):
    joined = manifest.merge(split_table, on="sample_id", validate="one_to_one")
    for _, samples in joined.groupby(["source", "letter"]):
        actual = samples["split"].value_counts(normalize=True)
        allowed = allowed_deviation(len(samples)) + 1e-12
        for split, target in SPLIT_RATIOS.items():
            assert actual.get(split, 0.0) == pytest.approx(target, abs=allowed)


def test_splits_are_balanced_group_safe_and_deterministic():
    manifest, near_dups = make_fake_inputs()

    first = build_splits(manifest, near_dups, seed=42)
    second = build_splits(manifest, near_dups, seed=42)

    assert set(first) == {"kaggle", "azslfs"}
    full_split = pd.concat(first.values(), ignore_index=True)
    assert list(full_split.columns) == ["sample_id", "split"]
    assert full_split["sample_id"].is_unique
    assert set(full_split["split"]) == set(SPLIT_RATIOS)
    assert_ratios(full_split, manifest)

    grouped = near_dups.merge(full_split, on="sample_id", validate="one_to_one")
    assert grouped.groupby("group_id")["split"].nunique().max() == 1

    for source in first:
        pd.testing.assert_frame_equal(first[source], second[source])


def test_write_splits_creates_only_the_two_assigned_csvs(tmp_path):
    manifest, near_dups = make_fake_inputs()
    splits = build_splits(manifest, near_dups, seed=42)

    written = write_splits(splits, tmp_path / "splits")

    assert set(written) == {"kaggle", "azslfs"}
    assert {path.name for path in written.values()} == {"kaggle.csv", "azslfs.csv"}
    for source, path in written.items():
        table = pd.read_csv(path)
        assert list(table.columns) == ["sample_id", "split"]
        assert table.equals(splits[source])


def test_missing_near_duplicate_id_is_rejected():
    manifest, near_dups = make_fake_inputs()

    with pytest.raises(ValueError, match="IDs do not match"):
        build_splits(manifest, near_dups.iloc[1:].copy(), seed=42)


@pytest.mark.data
@pytest.mark.skipif(
    not all(path.exists() for path in (MANIFEST, NEAR_DUPS, KAGGLE_SPLIT, AZSLFS_SPLIT)),
    reason="Real split inputs or outputs are not available yet",
)
def test_real_splits_match_contract():
    manifest = pd.read_csv(MANIFEST, dtype={"sample_id": str, "source": str, "letter": str})
    near_dups = pd.read_csv(NEAR_DUPS, dtype={"sample_id": str, "group_id": str})
    outputs = {
        "kaggle": pd.read_csv(KAGGLE_SPLIT, dtype={"sample_id": str, "split": str}),
        "azslfs": pd.read_csv(AZSLFS_SPLIT, dtype={"sample_id": str, "split": str}),
    }

    joined_outputs = []
    for source, table in outputs.items():
        assert list(table.columns) == ["sample_id", "split"]
        assert table["sample_id"].is_unique
        assert set(table["split"]) == set(SPLIT_RATIOS)
        source_manifest = manifest.loc[manifest["source"] == source]
        assert set(table["sample_id"]) == set(source_manifest["sample_id"])
        assert_ratios(table, source_manifest)
        joined_outputs.append(table)

    all_splits = pd.concat(joined_outputs, ignore_index=True)
    group_splits = near_dups.merge(all_splits, on="sample_id", validate="one_to_one")
    assert group_splits.groupby("group_id")["split"].nunique().max() == 1
