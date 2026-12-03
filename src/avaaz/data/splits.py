"""Build deterministic, group-aware train/validation/test splits."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from avaaz.labels import LABEL_ID


SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RATIO_TOLERANCE = 0.02
N_FOLDS = 20
OUTPUT_FILES = {"kaggle": "kaggle.csv", "azslfs": "azslfs.csv"}
SPLIT_COLUMNS = ["sample_id", "split"]


def _validate_inputs(manifest, near_dups):
    manifest_required = {"sample_id", "source", "letter", "label"}
    groups_required = {"sample_id", "group_id"}
    missing_manifest = manifest_required - set(manifest.columns)
    missing_groups = groups_required - set(near_dups.columns)
    if missing_manifest:
        raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing_manifest))}")
    if missing_groups:
        raise ValueError(f"Near-duplicate table is missing columns: {', '.join(sorted(missing_groups))}")

    manifest = manifest.loc[:, ["sample_id", "source", "letter", "label"]].copy()
    near_dups = near_dups.loc[:, ["sample_id", "group_id"]].copy()

    for frame, column in ((manifest, "sample_id"), (near_dups, "sample_id")):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{column} must not be empty")
        frame[column] = frame[column].astype(str)

    if manifest["sample_id"].duplicated().any():
        duplicate = manifest.loc[manifest["sample_id"].duplicated(), "sample_id"].iloc[0]
        raise ValueError(f"Duplicate manifest sample_id: {duplicate}")
    if near_dups["sample_id"].duplicated().any():
        duplicate = near_dups.loc[near_dups["sample_id"].duplicated(), "sample_id"].iloc[0]
        raise ValueError(f"Duplicate near-duplicate sample_id: {duplicate}")

    if near_dups["group_id"].isna().any() or near_dups["group_id"].astype(str).str.strip().eq("").any():
        raise ValueError("group_id must not be empty")
    near_dups["group_id"] = near_dups["group_id"].astype(str)

    sources = set(manifest["source"].astype(str))
    expected_sources = set(OUTPUT_FILES)
    if sources != expected_sources:
        raise ValueError(
            "Manifest sources must be exactly kaggle and azslfs; "
            f"found {', '.join(sorted(sources)) or '(none)'}"
        )
    manifest["source"] = manifest["source"].astype(str)
    manifest["letter"] = manifest["letter"].astype(str)
    manifest["label"] = pd.to_numeric(manifest["label"], errors="raise")
    if manifest["label"].isna().any():
        raise ValueError("Manifest labels must not be empty")
    if not np.equal(manifest["label"], manifest["label"].astype(int)).all():
        raise ValueError("Manifest labels must be integers")
    manifest["label"] = manifest["label"].astype(int)

    expected_labels = manifest["letter"].map(LABEL_ID)
    if expected_labels.isna().any():
        unknown = manifest.loc[expected_labels.isna(), "letter"].iloc[0]
        raise ValueError(f"Unknown letter in manifest: {unknown}")
    if not expected_labels.eq(manifest["label"]).all():
        raise ValueError("Manifest labels do not match letter IDs in avaaz.labels")

    manifest_ids = set(manifest["sample_id"])
    group_ids = set(near_dups["sample_id"])
    if manifest_ids != group_ids:
        missing = sorted(manifest_ids - group_ids)
        extra = sorted(group_ids - manifest_ids)
        details = []
        if missing:
            details.append(f"missing groups for {len(missing)} manifest sample(s), e.g. {missing[0]}")
        if extra:
            details.append(f"{len(extra)} extra sample(s), e.g. {extra[0]}")
        raise ValueError("Manifest and near-duplicate IDs do not match: " + "; ".join(details))

    joined = manifest.merge(near_dups, on="sample_id", how="left", validate="one_to_one")
    joined = joined.sort_values("sample_id", kind="stable").reset_index(drop=True)
    for source in expected_sources:
        if not (joined["source"] == source).any():
            raise ValueError(f"Manifest has no samples for source {source}")
    return joined


def allowed_deviation(n_samples, tolerance=RATIO_TOLERANCE):
    """Return the allowed ratio error: the tolerance, or one sample for small classes."""
    return max(tolerance, 1.0 / n_samples)


def build_splits(manifest, near_dups, *, seed=42, tolerance=RATIO_TOLERANCE):
    """Return source-specific split tables while keeping every group together.

    Splitting is performed once across both sources. The source and label form
    the stratification class, so a cross-source near-duplicate group cannot
    leak between train, validation, and test.
    """
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite, nonnegative number")

    data = _validate_inputs(manifest, near_dups)
    strata = data["source"] + "::" + data["label"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=int(seed))
    fold_for_row = np.full(len(data), -1, dtype=np.int16)

    try:
        for fold, (_, held_out) in enumerate(
            splitter.split(np.zeros((len(data), 1)), strata, groups=data["group_id"])
        ):
            fold_for_row[held_out] = fold
    except ValueError as exc:
        raise ValueError(f"Cannot form 20 group-stratified folds: {exc}") from exc

    if (fold_for_row < 0).any():
        raise RuntimeError("The stratified splitter did not assign every sample to a fold")

    # Combine 20 approximately equal folds into 70/15/15 partitions.
    fold_order = np.random.default_rng(int(seed)).permutation(N_FOLDS)
    fold_to_split = {
        fold: split
        for split, folds in (
            ("train", fold_order[:14]),
            ("val", fold_order[14:17]),
            ("test", fold_order[17:]),
        )
        for fold in folds
    }
    data["split"] = [fold_to_split[fold] for fold in fold_for_row]

    group_split_counts = data.groupby("group_id", sort=False)["split"].nunique()
    if (group_split_counts > 1).any():
        raise RuntimeError("A near-duplicate group was assigned to more than one split")

    for (source, letter), samples in data.groupby(["source", "letter"], sort=True):
        observed = samples["split"].value_counts(normalize=True)
        allowed = allowed_deviation(len(samples), tolerance)
        for split, target in SPLIT_RATIOS.items():
            ratio = float(observed.get(split, 0.0))
            if abs(ratio - target) > allowed + 1e-12:
                raise ValueError(
                    f"Group-aware split for {source}/{letter} is outside the "
                    f"±{allowed:.1%} tolerance: {split}={ratio:.1%}, expected {target:.0%}. "
                    "The current near-duplicate groups may be too large to meet the target."
                )

    return {
        source: data.loc[data["source"] == source, SPLIT_COLUMNS]
        .sort_values("sample_id", kind="stable")
        .reset_index(drop=True)
        for source in OUTPUT_FILES
    }


def write_splits(splits, output_dir):
    """Write kaggle.csv and azslfs.csv atomically to ``output_dir``."""
    if set(splits) != set(OUTPUT_FILES):
        raise ValueError(f"Split tables must be provided for: {', '.join(OUTPUT_FILES)}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for source, filename in OUTPUT_FILES.items():
        table = splits[source]
        if list(table.columns) != SPLIT_COLUMNS:
            raise ValueError(f"{source} split must have columns {SPLIT_COLUMNS}")
        destination = output_dir / filename
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=output_dir, delete=False
            ) as stream:
                temporary = Path(stream.name)
                table.to_csv(stream, index=False, lineterminator="\n")
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        written[source] = destination
    return written
