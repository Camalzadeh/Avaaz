"""Evaluate a Kaggle-trained landmark model on AzSLD letter clips."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avaaz.data.azsld_clips import AzsldClipDataset  # noqa: E402
from avaaz.data.landmark_sequences import collate_landmark_sequences  # noqa: E402
from avaaz.evaluation import PROBABILITY_COLUMNS  # noqa: E402
from avaaz.paths import PROCESSED, SPLITS  # noqa: E402
from avaaz.predict import _resolve_run_dir, load_run, predict  # noqa: E402
from avaaz.train import _load_config, _write_yaml  # noqa: E402


def _write_split_predictions(path, split, output):
    columns = ["sample_id", "split", "label", "pred", *PROBABILITY_COLUMNS]
    existing_rows = []
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != columns:
                raise ValueError("preds.csv does not have the expected prediction columns")
            existing_rows = list(reader)
        if split == "test" and any(row["split"] == "test" for row in existing_rows):
            raise ValueError("Test predictions already exist; the test split can only be run once")
        existing_rows = [row for row in existing_rows if row["split"] != split]

    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(existing_rows)
            for sample_id, label, prediction, probabilities in zip(
                output["sample_ids"],
                output["labels"],
                output["predictions"],
                output["probabilities"],
                strict=True,
            ):
                row = {
                    "sample_id": sample_id,
                    "split": split,
                    "label": label,
                    "pred": prediction,
                }
                row.update(
                    {
                        column: float(probability)
                        for column, probability in zip(PROBABILITY_COLUMNS, probabilities, strict=True)
                    }
                )
                writer.writerow(row)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_cross_domain(
    run_dir,
    *,
    split="val",
    annotations=PROCESSED / "azsld_letters.csv",
    split_file=SPLITS / "azsld.csv",
    landmarks_dir=ROOT / "data" / "landmarks" / "azsld",
    out_dir=None,
    device=None,
):
    """Run a saved Kaggle landmark model on AzSLD clips and write run outputs."""
    resolved_run = _resolve_run_dir(run_dir)
    config = _load_config(resolved_run / "config.yaml")
    model_name = config["model"]["name"]
    if model_name not in {"static_mlp", "landmark_gru"}:
        raise ValueError(f"Cross-domain clip evaluation requires a landmark model, got {model_name!r}")

    target_dir = Path(out_dir) if out_dir is not None else resolved_run.parent / f"{resolved_run.name}_on_azsld"
    target_dir.mkdir(parents=True, exist_ok=True)

    max_frames = int(config.get("data", {}).get("max_frames", 64))
    batch_size = int(config.get("train", {}).get("batch_size", 32))
    dataset = AzsldClipDataset(
        annotations,
        split_file,
        landmarks_dir,
        split=split,
        max_frames=max_frames,
    )
    model = load_run(resolved_run, device=device)
    output = predict(
        model,
        dataset,
        collate_landmark_sequences,
        next(model.parameters()).device,
        batch_size=batch_size,
    )

    saved_config = {
        **config,
        "data": {
            **config.get("data", {}),
            "source": "azsld",
            "annotations": str(annotations),
            "split_file": str(split_file),
            "landmarks_dir": str(landmarks_dir),
            "max_frames": max_frames,
        },
        "source_run": str(resolved_run),
    }
    _write_yaml(target_dir / "config.yaml", saved_config)
    _write_split_predictions(target_dir / "preds.csv", split, output)
    return target_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Trained landmark run directory")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="AzSLD split to evaluate")
    parser.add_argument("--annotations", type=Path, default=PROCESSED / "azsld_letters.csv")
    parser.add_argument("--split-file", type=Path, default=SPLITS / "azsld.csv")
    parser.add_argument("--landmarks-dir", type=Path, default=ROOT / "data" / "landmarks" / "azsld")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default=None, help="Optional torch device (for example cpu)")
    args = parser.parse_args(argv)
    try:
        target_dir = run_cross_domain(
            args.run,
            split=args.split,
            annotations=args.annotations,
            split_file=args.split_file,
            landmarks_dir=args.landmarks_dir,
            out_dir=args.out_dir,
            device=args.device,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {args.split} cross-domain predictions to {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())