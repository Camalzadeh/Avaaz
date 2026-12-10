
"""Build sentence-level splits for AzSLD letter sequences."""

from collections import Counter
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from avaaz.data.splits import SPLIT_RATIOS
from avaaz.labels import LABEL_ID


ANNOTATION_COLUMNS = {
    "sample_id",
    "recording_id",
    "sentence",
    "letter",
    "label",
    "start",
    "end",
}
SPLIT_COLUMNS = ["sample_id", "split"]


def slice_recording(xyz, present, score, start, end):
    """Slice one letter clip from a whole recording; end is inclusive."""
    xyz = np.asarray(xyz)
    present = np.asarray(present)
    score = np.asarray(score)

    if xyz.ndim != 4 or xyz.shape[1:] != (2, 21, 3):
        raise ValueError("xyz must have shape (T, 2, 21, 3)")

    n_frames = len(xyz)
    if present.shape != (n_frames, 2):
        raise ValueError("present must have shape (T, 2)")
    if score.shape != (n_frames, 2):
        raise ValueError("score must have shape (T, 2)")

    if isinstance(start, bool) or isinstance(end, bool):
        raise ValueError("start and end must be integers")

    if int(start) != start or int(end) != end:
        raise ValueError("start and end must be integers")

    start, end = int(start), int(end)

    if start < 0 or end < start or end >= n_frames:
        raise ValueError(
            f"Invalid frame range {start}:{end} for recording "
            f"with {n_frames} frames"
        )

    return (
        xyz[start : end + 1],
        present[start : end + 1],
        score[start : end + 1],
    )


def _validate_annotations(annotations):
    missing = ANNOTATION_COLUMNS - set(annotations.columns)
    if missing:
        raise ValueError(
            f"Annotations are missing columns: {', '.join(sorted(missing))}"
        )

    data = annotations.copy()

    for column in ("sample_id", "recording_id", "letter"):
        if data[column].isna().any():
            raise ValueError(f"{column} must not be empty")
        data[column] = data[column].astype(str).str.strip()
        if data[column].eq("").any():
            raise ValueError(f"{column} must not be empty")

    if data["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id in annotations")

    # IDs become filenames, so reject path separators and traversal.
    for recording_id in data["recording_id"]:
        if (
            recording_id in {".", ".."}
            or "/" in recording_id
            or "\\" in recording_id
        ):
            raise ValueError(f"Unsafe recording_id: {recording_id}")

    for column in ("sentence", "label", "start", "end"):
        values = pd.to_numeric(data[column], errors="raise")
        if values.isna().any() or not np.equal(values, values.astype(int)).all():
            raise ValueError(f"{column} must contain integers")
        data[column] = values.astype(int)

    unknown = ~data["letter"].isin(LABEL_ID)
    if unknown.any():
        letter = data.loc[unknown, "letter"].iloc[0]
        raise ValueError(f"Unknown AzSL letter: {letter}")

    expected_labels = data["letter"].map(LABEL_ID)
    if not expected_labels.eq(data["label"]).all():
        raise ValueError("label values do not match avaaz.labels")

    if (data["start"] < 0).any() or (data["end"] < data["start"]).any():
        raise ValueError("Invalid annotation frame range")

    sentence_counts = data.groupby("recording_id")["sentence"].nunique()
    if (sentence_counts > 1).any():
        raise ValueError("A recording_id is assigned to multiple sentences")

    return data.sort_values(
        ["sentence", "recording_id", "start", "sample_id"],
        kind="stable",
    ).reset_index(drop=True)


def validate_landmark_slices(annotations, landmark_dir):
    """Check every annotation range against its whole-recording landmarks."""
    landmark_dir = Path(landmark_dir)

    for recording_id, rows in annotations.groupby("recording_id", sort=False):
        path = landmark_dir / f"{recording_id}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Landmark file not found: {path}")

        with np.load(path, allow_pickle=False) as data:
            required = {"xyz", "present", "score", "fps"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(
                    f"{path.name} is missing arrays: {', '.join(sorted(missing))}"
                )

            xyz = data["xyz"]
            present = data["present"]
            score = data["score"]
            fps = data["fps"]

            if fps.shape != () or not np.isfinite(float(fps)) or float(fps) <= 0:
                raise ValueError(f"Invalid fps in {path}")

            for _, row in rows.iterrows():
                # The returned arrays are the exact letter clip.
                slice_recording(
                    xyz,
                    present,
                    score,
                    row["start"],
                    row["end"],
                )


def build_sentence_splits(annotations, *, seed=42):
    """Assign whole sentences to train/val/test and enforce the test minimum."""
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    data = _validate_annotations(annotations)
    sentences = sorted(data["sentence"].unique().tolist())

    if len(sentences) < 2:
        raise ValueError("At least two different sentences are needed for a split")

    rng = np.random.default_rng(int(seed))
    shuffled = rng.permutation(sentences).tolist()
    tie_order = {sentence: index for index, sentence in enumerate(shuffled)}

    # Count how many clips of each letter occur in each sentence.
    sentence_letter_counts = {}
    sentence_sizes = {}

    for sentence, rows in data.groupby("sentence"):
        sentence_letter_counts[sentence] = Counter(rows["letter"])
        sentence_sizes[sentence] = len(rows)

    total_letter_counts = Counter(data["letter"])
    eligible_letters = {
        letter for letter, count in total_letter_counts.items() if count >= 10
    }
    test_counts = Counter()
    test_sentences = []

    # Greedily select whole sentences until every eligible letter has
    # at least three clips in test. Always leave one sentence for train.
    while any(test_counts[letter] < 3 for letter in eligible_letters):
        candidates = [
            sentence
            for sentence in sentences
            if sentence not in test_sentences
            and len(sentences) - len(test_sentences) > 1
        ]

        scored = []
        for sentence in candidates:
            counts = sentence_letter_counts[sentence]
            gain = sum(
                max(0, min(counts[letter], 3 - test_counts[letter]))
                for letter in eligible_letters
            )
            if gain > 0:
                scored.append(
                    (
                        -gain,
                        sentence_sizes[sentence],
                        tie_order[sentence],
                        sentence,
                    )
                )

        if not scored:
            unmet = [
                letter
                for letter in sorted(eligible_letters)
                if test_counts[letter] < 3
            ]
            raise ValueError(
                "Cannot satisfy the minimum test count while keeping "
                f"sentences intact. Unmet letters: {unmet}"
            )

        chosen = min(scored)[-1]
        test_sentences.append(chosen)
        test_counts.update(sentence_letter_counts[chosen])

    # Aim for approximately the project's 15% test group ratio.
    target_test_groups = max(
        1, ceil(len(sentences) * SPLIT_RATIOS["test"])
    )
    while (
        len(test_sentences) < target_test_groups
        and len(sentences) - len(test_sentences) > 1
    ):
        candidates = [
            sentence for sentence in sentences if sentence not in test_sentences
        ]
        chosen = min(
            candidates,
            key=lambda sentence: (
                sentence_sizes[sentence],
                tie_order[sentence],
            ),
        )
        test_sentences.append(chosen)
        test_counts.update(sentence_letter_counts[chosen])

    remaining = [
        sentence for sentence in sentences if sentence not in test_sentences
    ]

    # Select validation sentences, but always leave at least one train sentence.
    target_val_groups = ceil(len(sentences) * SPLIT_RATIOS["val"])
    n_val = min(target_val_groups, max(0, len(remaining) - 1))
    val_sentences = sorted(
        remaining,
        key=lambda sentence: tie_order[sentence],
    )[:n_val]

    split_by_sentence = {
        sentence: "test" for sentence in test_sentences
    }
    split_by_sentence.update(
        {sentence: "val" for sentence in val_sentences}
    )
    split_by_sentence.update(
        {
            sentence: "train"
            for sentence in remaining
            if sentence not in val_sentences
        }
    )

    data["split"] = data["sentence"].map(split_by_sentence)

    # Final safety checks.
    if data["split"].isna().any():
        raise RuntimeError("Some samples were not assigned to a split")

    for letter in eligible_letters:
        count = int(
            ((data["letter"] == letter) & (data["split"] == "test")).sum()
        )
        if count < 3:
            raise RuntimeError(
                f"Test minimum failed for {letter}: only {count} clips"
            )

    return (
        data[SPLIT_COLUMNS]
        .sort_values("sample_id", kind="stable")
        .reset_index(drop=True)
    )


def _as_bool(value):
    return str(value).strip().lower() in {"true", "1"}


def find_unavailable_recordings(annotations, landmark_dir, report=None):
    """Recording ids without a landmark .npz or rejected (keep=False) in the report."""
    landmark_dir = Path(landmark_dir)
    recording_ids = set(annotations["recording_id"].astype(str).str.strip())

    unavailable = {
        recording_id
        for recording_id in recording_ids
        if not (landmark_dir / f"{recording_id}.npz").is_file()
    }

    if report is not None:
        rejected = report.loc[~report["keep"].map(_as_bool), "sample_id"]
        unavailable |= recording_ids & set(rejected.astype(str).str.strip())

    return sorted(unavailable)


def build_azsld_splits(annotations, landmark_dir, *, seed=42, report=None):
    """Drop unusable recordings, validate letter slices, return the split table."""
    data = _validate_annotations(annotations)

    unavailable = find_unavailable_recordings(data, landmark_dir, report)
    if unavailable:
        data = data[~data["recording_id"].isin(unavailable)].reset_index(drop=True)

    if data.empty:
        raise FileNotFoundError(
            "Landmark file not found or no usable AzSLD recordings remain"
        )

    validate_landmark_slices(data, landmark_dir)
    return build_sentence_splits(data, seed=seed)

  


def write_azsld_splits(splits, output_path):
    """Write the two-column split CSV atomically."""
    if list(splits.columns) != SPLIT_COLUMNS:
        raise ValueError(f"Split table must have columns {SPLIT_COLUMNS}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            splits.to_csv(stream, index=False, lineterminator="\n")
        temporary.replace(output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return output_path
