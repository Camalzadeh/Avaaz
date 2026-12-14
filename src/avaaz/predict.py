"""Load trained Avaaz runs and generate class predictions."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader

from avaaz.evaluation import PROBABILITY_COLUMNS
from avaaz.train import ROOT, _load_config, build_datasets, build_model


def _resolve_run_dir(run_dir):
    path = Path(run_dir).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {path}")
    return path


def _project_root(run_dir):
    return run_dir.parent.parent if run_dir.parent.name == "runs" else ROOT


def best_checkpoint_path(run_dir, checkpoints_dir=None):
    """Locate the best checkpoint using the same layout as training."""
    run_dir = _resolve_run_dir(run_dir)
    project_root = _project_root(run_dir)
    if checkpoints_dir is None:
        checkpoint_path = project_root / "checkpoints" / run_dir.name / "best.pt"
    else:
        checkpoint_path = Path(checkpoints_dir).expanduser() / run_dir.name / "best.pt"
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_root / checkpoint_path
    return checkpoint_path


def load_run(run_dir, *, device=None, checkpoints_dir=None):
    """Build a model from a run's config and load its best checkpoint."""
    run_dir = _resolve_run_dir(run_dir)
    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run config not found: {config_path}")
    config = _load_config(config_path)

    checkpoint_path = best_checkpoint_path(run_dir, checkpoints_dir)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_config = dict(config["model"])
    # The fine-tuned checkpoint already contains the backbone weights.
    if model_config.get("name") == "rgb_resnet18":
        model_config["pretrained"] = False
    model = build_model(model_config).to(target_device)
    checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid best checkpoint: {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict(model, dataset, collate, device, *, batch_size=32):
    """Return sample IDs, labels, predicted classes, and class probabilities."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if len(dataset) == 0:
        raise ValueError("Cannot predict an empty dataset")

    device = torch.device(device)
    model.to(device)
    was_training = model.training
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )
    output = {"sample_ids": [], "labels": [], "predictions": [], "probabilities": []}
    try:
        with torch.inference_mode():
            for batch in loader:
                x = batch["x"].to(device, non_blocking=device.type == "cuda")
                mask = batch.get("mask")
                if mask is not None:
                    mask = mask.to(device, non_blocking=device.type == "cuda")
                labels = batch["label"].to(device=device, dtype=torch.long)
                logits = model(x, mask)
                if logits.ndim != 2 or logits.shape[1] != len(PROBABILITY_COLUMNS):
                    raise ValueError(f"Model must return (batch, 32) logits, got {tuple(logits.shape)}")
                probabilities = torch.softmax(logits, dim=1)
                if not torch.isfinite(probabilities).all():
                    raise ValueError("Model produced non-finite probabilities")
                output["sample_ids"].extend(batch["sample_id"])
                output["labels"].extend(labels.cpu().tolist())
                output["predictions"].extend(probabilities.argmax(dim=1).cpu().tolist())
                output["probabilities"].extend(probabilities.cpu().tolist())
    finally:
        model.train(was_training)
    return output


def append_test_predictions(run_dir, *, device=None):
    """Predict the test split once, append rows, and refresh run metrics."""
    run_dir = _resolve_run_dir(run_dir)
    predictions_path = run_dir / "preds.csv"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Run predictions not found: {predictions_path}")

    columns = ["sample_id", "split", "label", "pred", *PROBABILITY_COLUMNS]
    with predictions_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError("preds.csv does not have the expected prediction columns")
        existing_rows = list(reader)
    if any(row["split"] == "test" for row in existing_rows):
        raise ValueError("Test predictions already exist; the test split can only be run once")

    config = _load_config(run_dir / "config.yaml")
    datasets, collate = build_datasets(
        config,
        root=_project_root(run_dir),
        seed=config["seed"],
        splits=("test",),
    )
    model = load_run(run_dir, device=device)
    output = predict(
        model,
        datasets["test"],
        collate,
        next(model.parameters()).device,
        batch_size=int(config.get("train", {}).get("batch_size", 32)),
    )

    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=run_dir, delete=False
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
                row = {"sample_id": sample_id, "split": "test", "label": label, "pred": prediction}
                row.update(
                    {
                        column: float(probability)
                        for column, probability in zip(PROBABILITY_COLUMNS, probabilities, strict=True)
                    }
                )
                writer.writerow(row)
        temporary.replace(predictions_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    environment = os.environ.copy()
    source_path = str(ROOT / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (source_path, environment.get("PYTHONPATH", "")) if part
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--run", str(run_dir)],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        details = result.stderr.strip() or result.stdout.strip() or f"eval.py exited with {result.returncode}"
        raise RuntimeError(details)
    return predictions_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Run directory, for example runs/landmark_gru")
    args = parser.parse_args(argv)
    try:
        output = append_test_predictions(args.run)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote test predictions and refreshed metrics in {output.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
