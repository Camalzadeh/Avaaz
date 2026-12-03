import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from avaaz.constants import Media, Source
from avaaz.labels import LETTERS

SPLITS = ("train", "val", "test")
SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SOURCE_NAMES = {
    Source.KAGGLE.value: "Kaggle AzSL",
    Source.AZSLFS.value: "AzSLD Fingerspelling",
}


@dataclass(frozen=True)
class CardInputs:
    manifest: pd.DataFrame
    near_dups: pd.DataFrame
    splits: pd.DataFrame
    manifest_errors: pd.DataFrame | None = None
    landmark_report: pd.DataFrame | None = None
    azsld_letters: pd.DataFrame | None = None


def read_optional(path):
    path = Path(path)
    return pd.read_csv(path, dtype={"sample_id": str}) if path.exists() else None


def load_inputs(processed_dir, splits_dir):
    processed_dir = Path(processed_dir)
    splits_dir = Path(splits_dir)
    split_tables = []
    for source in SOURCE_NAMES:
        table = pd.read_csv(splits_dir / f"{source}.csv", dtype={"sample_id": str, "split": str})
        split_tables.append(table)
    return CardInputs(
        manifest=pd.read_csv(processed_dir / "manifest.csv", dtype={"sample_id": str}),
        near_dups=pd.read_csv(processed_dir / "near_dups.csv", dtype={"sample_id": str, "group_id": str}),
        splits=pd.concat(split_tables, ignore_index=True),
        manifest_errors=read_optional(processed_dir / "manifest_errors.csv"),
        landmark_report=read_optional(processed_dir / "landmark_report.csv"),
        azsld_letters=read_optional(processed_dir / "azsld_letters.csv"),
    )


def joined(inputs):
    data = inputs.manifest.merge(inputs.splits, on="sample_id", how="left", validate="one_to_one")
    data = data.merge(inputs.near_dups, on="sample_id", how="left", validate="one_to_one")
    if data["split"].isna().any():
        missing = data.loc[data["split"].isna(), "sample_id"].iloc[0]
        raise ValueError(f"Sample without a split: {missing}")
    return data


def letter_split_counts(data):
    counts = (
        data.groupby(["source", "letter", "split"]).size()
        .unstack(["source", "split"], fill_value=0)
        .reindex(index=list(LETTERS), fill_value=0)
    )
    columns = pd.MultiIndex.from_product([list(SOURCE_NAMES), SPLITS])
    return counts.reindex(columns=columns, fill_value=0).astype(int)


def letter_rows(counts):
    rows = []
    for letter in counts.index:
        cells = [letter]
        for source in SOURCE_NAMES:
            values = [int(counts.loc[letter, (source, split)]) for split in SPLITS]
            cells.extend(str(value) for value in values)
            cells.append(str(sum(values)))
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def source_summary(data):
    rows = []
    for source, name in SOURCE_NAMES.items():
        part = data[data["source"] == source]
        split_counts = part["split"].value_counts()
        rows.append([
            name,
            len(part),
            (part["media"] == Media.IMAGE.value).sum(),
            (part["media"] == Media.VIDEO.value).sum(),
            *(int(split_counts.get(split, 0)) for split in SPLITS),
            part["letter"].nunique(),
        ])
    return markdown_table(
        ["Source", "Samples", "Images", "Videos", "Train", "Val", "Test", "Letters"], rows
    )


def group_summary(data):
    rows = []
    for source, name in SOURCE_NAMES.items():
        part = data[data["source"] == source]
        sizes = part.groupby("group_id").size()
        rows.append([
            name,
            sizes.size,
            int((sizes > 1).sum()),
            int(sizes[sizes > 1].sum()),
            int(sizes.max()),
        ])
    return markdown_table(
        ["Source", "Groups", "Groups with >1 sample", "Samples in those groups", "Largest group"], rows
    )


def media_summary(data):
    images = data[data["media"] == Media.IMAGE.value]
    sizes = (images["width"].astype(str) + "×" + images["height"].astype(str)).value_counts()
    top_sizes = ", ".join(f"{size} ({count})" for size, count in sizes.head(5).items())
    videos = data[data["media"] == Media.VIDEO.value]
    lines = [f"- Image sizes (most common): {top_sizes}."]
    if not videos.empty:
        frames = videos["n_frames"]
        fps = videos["fps"].round(1).value_counts()
        top_fps = ", ".join(f"{value:g} ({count})" for value, count in fps.head(5).items())
        lines.append(
            f"- Video length: {int(frames.min())}–{int(frames.max())} frames, "
            f"median {int(frames.median())}."
        )
        lines.append(f"- Video frame rate (most common): {top_fps}.")
    return "\n".join(lines)


def removed_section(inputs):
    lines = []
    errors = inputs.manifest_errors
    if errors is not None:
        lines.append(f"Files the manifest could not read: {len(errors)}.")
    else:
        lines.append("Files the manifest could not read: see the output of `scripts/01_manifest.py`.")
    report = inputs.landmark_report
    if report is None:
        lines.append("Landmark cleaning (task 7) has not run yet; this section is filled after it.")
        return "\n\n".join(lines)
    dropped = report[~report["keep"].astype(bool)]
    reasons = dropped["reason"].fillna("unknown").value_counts()
    table = markdown_table(["Reason", "Samples"], [[reason, count] for reason, count in reasons.items()])
    lines.append(f"Landmark cleaning dropped {len(dropped)} of {len(report)} samples.")
    lines.append(table)
    return "\n\n".join(lines)


def azsld_section(letters):
    if letters is None:
        return "Letter clips from AzSLD Sentences are added after task 4."
    counts = letters["letter"].value_counts()
    missing = [letter for letter in LETTERS if letter not in counts.index]
    lines = [
        f"{len(letters)} letter clips from {letters['recording_id'].nunique()} recordings "
        f"of {letters['sentence'].nunique()} sentences.",
        "Letters without clips: " + (", ".join(missing) if missing else "none") + ".",
    ]
    return "\n\n".join(lines)


def plot_letter_counts(counts, path):
    sources = list(SOURCE_NAMES)
    figure, axes = plt.subplots(len(sources), 1, figsize=(10, 6.4), sharex=True)
    positions = range(len(counts.index))
    for axis, source in zip(axes, sources):
        bottom = pd.Series(0, index=counts.index)
        for split in SPLITS:
            values = counts[(source, split)]
            axis.bar(
                positions, values, bottom=bottom, width=0.72, color=SPLIT_COLORS[split],
                edgecolor="white", linewidth=1.0, label=split,
            )
            bottom = bottom + values
        axis.set_title(SOURCE_NAMES[source], loc="left", fontsize=11, color=TEXT)
        axis.set_ylabel("Samples", color=TEXT_MUTED)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(colors=TEXT_MUTED, length=0)
    axes[-1].set_xticks(list(positions), list(counts.index))
    axes[0].legend(ncols=3, frameon=False, loc="upper right", labelcolor=TEXT)
    figure.suptitle("Samples per letter and split", x=0.01, ha="left", color=TEXT, fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_video_lengths(data, path):
    videos = data[data["media"] == Media.VIDEO.value]
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.hist(videos["n_frames"], bins=30, color=SPLIT_COLORS["train"], edgecolor="white", linewidth=1.0)
    axis.set_title("Kaggle video length (dynamic letters)", loc="left", fontsize=11, color=TEXT)
    axis.set_xlabel("Frames", color=TEXT_MUTED)
    axis.set_ylabel("Videos", color=TEXT_MUTED)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=TEXT_MUTED, length=0)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def render_card(inputs, figures_rel):
    data = joined(inputs)
    counts = letter_split_counts(data)
    letter_header = ["Letter"] + [
        f"{SOURCE_NAMES[source]} {part}" for source in SOURCE_NAMES for part in (*SPLITS, "total")
    ]
    letter_table = "\n".join(
        ["| " + " | ".join(letter_header) + " |", "|" + "---|" * len(letter_header), *letter_rows(counts)]
    )
    return f"""# Data card

Generated by `python scripts/05_data_card.py`. Do not edit by hand; rerun the script after the data changes.

## Sources

| Source | Link | License | Role in Avaaz |
|---|---|---|---|
| Kaggle AzSL (Nazimzada, 2022) | https://www.kaggle.com/datasets/aykhannazimzada/azsl-dataset | Unknown (being clarified) | train / val / test |
| AzSLD Fingerspelling (Alishzade & Hasanov) | https://doi.org/10.5281/zenodo.14222948 | CC BY 4.0 | extra train / val / test |
| AzSLD Sentences (Alishzade & Hasanov) | https://doi.org/10.5281/zenodo.14222948 | CC BY 4.0 | native out-of-domain test |

## Size and splits

{source_summary(data)}

Splits are 70 / 15 / 15, stratified by letter and source, with every near-duplicate group in one split (seed 42).

## Near-duplicate groups

{group_summary(data)}

Kaggle groups come from perceptual hashes (Hamming distance ≤ 6). AzSLD dynamic-letter frames are grouped in
20 contiguous blocks per letter, because the zip has frame numbers but no video id.

## Images and videos

{media_summary(data)}

![Video length]({figures_rel}/data_video_lengths.png)

## Samples per letter

![Samples per letter and split]({figures_rel}/data_letter_counts.png)

{letter_table}

## Removed samples

{removed_section(inputs)}

## AzSLD Sentences (native test)

{azsld_section(inputs.azsld_letters)}

## Limitations

- Neither dataset has signer ids, so splits cannot be signer-independent. Kaggle splits use near-duplicate
  groups instead; this is reported as a limitation.
- Kaggle classes are imbalanced, so macro-F1 is the main metric and training uses class weights.
- AzSLD Fingerspelling dynamic letters are frames without a video id; contiguous blocks reduce, but cannot
  rule out, leakage between neighbouring blocks.
- AzSLD Sentences has no clips for some letters, so native results cover only the letters it contains.
"""


def build_data_card(processed_dir, splits_dir, card_path, figures_dir):
    inputs = load_inputs(processed_dir, splits_dir)
    card_path = Path(card_path)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    data = joined(inputs)
    plot_letter_counts(letter_split_counts(data), figures_dir / "data_letter_counts.png")
    plot_video_lengths(data, figures_dir / "data_video_lengths.png")
    figures_rel = Path(os.path.relpath(figures_dir, card_path.parent)).as_posix()
    card_path.write_text(render_card(inputs, figures_rel), encoding="utf-8", newline="\n")
    return card_path
