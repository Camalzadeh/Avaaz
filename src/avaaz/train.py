"""Shared deterministic training entry point for all Avaaz baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from avaaz.data.datasets import ImageDataset, collate_rgb
from avaaz.data.landmark_sequences import LandmarkSequenceDataset, collate_landmark_sequences
from avaaz.labels import CONFUSABLE_PAIRS, LABEL_ID, LETTERS, NUM_CLASSES, STATIC
from avaaz.models.landmark import StaticMLP
from avaaz.models.landmark_gru import LandmarkGRU
from avaaz.models.rgb import RGBResNet18, SmallCNN

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs"
CHECKPOINTS_DIR = ROOT / "checkpoints"
LOG_COLUMNS = ("epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1", "lr")


def seed_everything(seed):
    """Seed Python, NumPy, PyTorch, CUDA, and deterministic backend behavior."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def compute_class_weights(labels, num_classes=NUM_CLASSES):
    """Return inverse-frequency weights normalized to sum to ``num_classes``.

    Classes absent from the training data receive zero weight. This supports the
    24-class static MLP while keeping the shared model head at 32 outputs.
    """
    if not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    targets = torch.as_tensor(list(labels), dtype=torch.long)
    if targets.numel() == 0:
        raise ValueError("Cannot compute class weights for an empty training set")
    if torch.any(targets < 0) or torch.any(targets >= num_classes):
        raise ValueError(f"labels must be integers in [0, {num_classes - 1}]")

    counts = torch.bincount(targets, minlength=num_classes).to(torch.float64)
    present = counts > 0
    weights = torch.zeros(num_classes, dtype=torch.float64)
    weights[present] = counts[present].reciprocal()
    weights *= num_classes / weights.sum()
    return weights.to(torch.float32)


def build_model(config):
    """Construct the requested model from a config's ``model`` section."""
    settings = dict(config)
    name = settings.pop("name", None)
    if name == "static_mlp":
        return StaticMLP(dropout=settings.get("dropout", 0.2))
    if name == "landmark_gru":
        return LandmarkGRU(
            hidden_size=settings.get("hidden_size", 128),
            num_layers=settings.get("num_layers", 1),
            num_classes=settings.get("num_classes", NUM_CLASSES),
            dropout=settings.get("dropout", 0.2),
        )
    if name == "small_cnn":
        return SmallCNN(
            num_classes=settings.get("num_classes", NUM_CLASSES),
            dropout=settings.get("dropout", 0.2),
        )
    if name == "rgb_resnet18":
        return RGBResNet18(pretrained=settings.get("pretrained", True))
    raise ValueError(f"Unsupported model name: {name!r}")


def build_datasets(config, *, root=ROOT, seed=0):
    """Build train/validation datasets and their model-appropriate collator."""
    model_name = config["model"]["name"]
    data = deepcopy(config.get("data", {}))
    if model_name in {"static_mlp", "landmark_gru"}:
        for key in ("manifest", "split_file", "landmarks_dir", "report"):
            if data.get(key) is not None:
                data[key] = _resolve_path(data[key], root)
        static_only = model_name == "static_mlp" and data.pop("static_only", False)
        if static_only:
            manifest = pd.read_csv(data["manifest"], dtype={"sample_id": str, "source": str})
            split_table = pd.read_csv(data["split_file"], dtype={"sample_id": str, "split": str})
            source = data.get("source", "kaggle")
            source_labels = manifest.loc[manifest["source"] == source, ["sample_id", "label"]]
            allowed = {LABEL_ID[letter] for letter in STATIC}
            filtered = split_table.merge(source_labels, on="sample_id", validate="one_to_one")
            available = {path.stem for path in Path(data["landmarks_dir"]).glob("*.npz")}
            filtered = filtered.loc[
                filtered["label"].isin(allowed) & filtered["sample_id"].isin(available),
                ["sample_id", "split"],
            ]
            with tempfile.TemporaryDirectory(prefix="avaaz_static_splits_") as folder:
                filtered_path = Path(folder) / "static_splits.csv"
                filtered.to_csv(filtered_path, index=False)
                static_data = {**data, "split_file": filtered_path}
                datasets = {
                    split: LandmarkSequenceDataset(**static_data, split=split, seed=seed)
                    for split in ("train", "val")
                }
        else:
            datasets = {
                split: LandmarkSequenceDataset(**data, split=split, seed=seed)
                for split in ("train", "val")
            }
        return datasets["train"], datasets["val"], collate_landmark_sequences

    for key in ("manifest", "kaggle_root", "azslfs_zip"):
        if data.get(key) is not None:
            data[key] = _resolve_path(data[key], root)
    if "split_files" in data:
        data["split_files"] = {
            source: _resolve_path(path, root) for source, path in data["split_files"].items()
        }
    datasets = {
        split: ImageDataset(**data, split=split)
        for split in ("train", "val")
    }
    return datasets["train"], datasets["val"], collate_rgb


def run_training(
    config,
    *,
    run_name=None,
    runs_dir=None,
    checkpoints_dir=None,
    resume=None,
    train_dataset=None,
    val_dataset=None,
    collate_fn=None,
    stop_after_epoch=None,
    device=None,
):
    """Train one config, write its run artifacts, and return the run directory.

    ``stop_after_epoch`` is primarily for checkpoint-resume tests and controlled
    preemption. It counts completed epochs and does not alter the saved config.
    """
    resolved = _load_config(config)
    seed = resolved["seed"]
    seed_everything(seed)
    model_name = resolved["model"]["name"]
    runs_root = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    checkpoints_root = Path(checkpoints_dir) if checkpoints_dir is not None else CHECKPOINTS_DIR
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    resume_path = _resolve_resume(resume, model_name, checkpoints_root)
    saved = _load_checkpoint(resume_path, device) if resume_path is not None else None
    if saved is not None:
        saved_name = saved["run_name"]
        if run_name is not None and run_name != saved_name:
            raise ValueError(f"Checkpoint belongs to run {saved_name!r}, not {run_name!r}")
        run_name = saved_name
        if _config_fingerprint(resolved) != saved["config_fingerprint"]:
            raise ValueError("The supplied config does not match the checkpoint config")
        run_dir = Path(saved["run_dir"]) if runs_dir is None else runs_root / run_name
        checkpoint_dir = Path(saved["checkpoint_dir"]) if checkpoints_dir is None else checkpoints_root / run_name
    else:
        run_name = run_name or _new_run_name(model_name)
        run_dir = runs_root / run_name
        checkpoint_dir = checkpoints_root / run_name
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"Run directory already contains files: {run_dir}")
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise FileExistsError(f"Checkpoint directory already contains files: {checkpoint_dir}")

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml(run_dir / "config.yaml", resolved)
    meta_path = run_dir / "meta.json"
    meta = _load_or_create_meta(meta_path, seed, device, resume=resume_path is not None)

    if (train_dataset is None) != (val_dataset is None):
        raise ValueError("train_dataset and val_dataset must be supplied together")
    if train_dataset is None:
        train_dataset, val_dataset, collate_fn = build_datasets(resolved, seed=seed)

    train_labels = _labels_for_dataset(train_dataset)
    class_weights = compute_class_weights(train_labels, resolved["model"].get("num_classes", NUM_CLASSES))
    train_settings = resolved.get("train", {})
    batch_size = int(train_settings.get("batch_size", 32))
    workers = int(train_settings.get("num_workers", 0))
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and num_workers must be nonnegative")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_fn,
        worker_init_fn=_seed_worker,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(seed + 1),
        pin_memory=device.type == "cuda",
    )
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Both train and validation datasets must contain samples")

    model = build_model(resolved["model"]).to(device)
    optimizer = _build_optimizer(model, train_settings)
    smoothing = float(train_settings.get("label_smoothing", 0.1))
    if not 0 <= smoothing <= 1:
        raise ValueError("label_smoothing must be in [0, 1]")
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=smoothing,
        reduction="sum",
    )

    history = []
    start_epoch = 0
    best_macro_f1 = float("-inf")
    best_epoch = 0
    stale_epochs = 0
    stopped_early = False
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = saved["history"]
        start_epoch = saved["next_epoch"]
        best_macro_f1 = saved["best_macro_f1"]
        best_epoch = saved["best_epoch"]
        stale_epochs = saved["stale_epochs"]
        stopped_early = saved.get("stopped_early", False)
        generator.set_state(saved["train_generator_state"])
        _restore_rng_state(saved["rng_state"])

    epochs = int(train_settings.get("epochs", 1))
    patience = int(train_settings.get("early_stopping_patience", 10))
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and early_stopping_patience must be positive")
    max_epoch = epochs if stop_after_epoch is None else min(epochs, int(stop_after_epoch))
    if max_epoch < 1:
        raise ValueError("stop_after_epoch must be positive")

    epoch_range = range(start_epoch, max_epoch) if not stopped_early else ()
    for epoch_index in epoch_range:
        train_loss = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_predictions = _run_epoch(model, val_loader, criterion, device)
        targets = val_predictions["labels"]
        predictions = val_predictions["predictions"]
        val_acc = float(np.mean(np.asarray(targets) == np.asarray(predictions)))
        val_macro_f1 = float(
            f1_score(targets, predictions, labels=range(NUM_CLASSES), average="macro", zero_division=0)
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch_index + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "lr": learning_rate,
        }
        history.append(row)
        _write_train_log(run_dir / "train_log.csv", history)

        improved = val_macro_f1 > best_macro_f1
        if improved:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch_index + 1
            stale_epochs = 0
            _save_checkpoint(
                checkpoint_dir / "best.pt",
                {"model_state_dict": model.state_dict(), "epoch": best_epoch, "val_macro_f1": best_macro_f1},
            )
        else:
            stale_epochs += 1

        stop_now = stale_epochs >= patience
        checkpoint = {
            "run_name": run_name,
            "run_dir": str(run_dir.resolve()),
            "checkpoint_dir": str(checkpoint_dir.resolve()),
            "config_fingerprint": _config_fingerprint(resolved),
            "next_epoch": epoch_index + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_macro_f1": best_macro_f1,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "stopped_early": stop_now,
            "train_generator_state": generator.get_state(),
            "rng_state": _capture_rng_state(),
        }
        _save_checkpoint(checkpoint_dir / "latest.pt", checkpoint)
        print(
            f"epoch {epoch_index + 1}/{epochs} "
            f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"val_macro_f1={val_macro_f1:.4f}"
        )
        if stop_now:
            stopped_early = True
            break

    completed = stopped_early or start_epoch >= epochs or (history and history[-1]["epoch"] >= epochs)
    if stop_after_epoch is not None and max_epoch < epochs and not stopped_early:
        completed = False
    if not completed:
        return run_dir

    best_path = checkpoint_dir / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training finished without saving a best checkpoint")
    best_state = _load_checkpoint(best_path, device)
    model.load_state_dict(best_state["model_state_dict"])
    val_loss, val_predictions = _run_epoch(model, val_loader, criterion, device, collect=True)
    metrics = _calculate_metrics(val_predictions, val_loss)
    metrics["best_epoch"] = best_state["epoch"]
    metrics["seed"] = seed
    _write_predictions(run_dir / "preds.csv", val_predictions)
    _write_json(run_dir / "metrics.json", {"val": metrics})
    meta["ended_at"] = _now()
    meta["best_epoch"] = best_state["epoch"]
    meta["device"] = str(device)
    _write_json(meta_path, meta)
    return run_dir


def _calculate_metrics(output, loss):
    labels = output["labels"]
    predictions = output["predictions"]
    probabilities = np.asarray(output["probabilities"], dtype=np.float64)
    matrix = confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))
    per_class_f1 = f1_score(labels, predictions, labels=range(NUM_CLASSES), average=None, zero_division=0)
    per_class = {
        letter: {"f1": float(per_class_f1[index]), "support": int(matrix[index].sum())}
        for index, letter in enumerate(LETTERS)
    }
    pairs = {
        f"{left}/{right}": {
            f"{left}_as_{right}": int(matrix[LABEL_ID[left], LABEL_ID[right]]),
            f"{right}_as_{left}": int(matrix[LABEL_ID[right], LABEL_ID[left]]),
        }
        for left, right in CONFUSABLE_PAIRS
    }
    return {
        "loss": float(loss),
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "macro_f1": float(f1_score(labels, predictions, labels=range(NUM_CLASSES), average="macro", zero_division=0)),
        "per_class": per_class,
        "pairs": pairs,
        "ece": _expected_calibration_error(labels, probabilities),
    }


def _expected_calibration_error(labels, probabilities, bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    confidences = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == np.asarray(labels)
    error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        inside = (confidences >= lower) & ((confidences < upper) if index < bins - 1 else (confidences <= upper))
        if inside.any():
            error += inside.mean() * abs(float(correct[inside].mean()) - float(confidences[inside].mean()))
    return float(error)


def _build_optimizer(model, settings):
    name = str(settings.get("optimizer", "Adam")).lower()
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    if name not in optimizers:
        raise ValueError(f"Unsupported optimizer: {settings.get('optimizer')}")
    learning_rate = float(settings.get("learning_rate", 1e-3))
    weight_decay = float(settings.get("weight_decay", 0.0))
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative")
    return optimizers[name](model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def _labels_for_dataset(dataset):
    if isinstance(dataset, Subset):
        parent = _labels_for_dataset(dataset.dataset)
        return [parent[int(index)] for index in dataset.indices]
    if isinstance(dataset, ImageDataset):
        return dataset.rows["label"].astype(int).tolist()
    if isinstance(dataset, LandmarkSequenceDataset):
        return [int(sample[1]) for sample in dataset.samples]
    if hasattr(dataset, "targets"):
        return [int(value) for value in dataset.targets]
    return [int(dataset[index]["label"]) for index in range(len(dataset))]


def _filter_labels(dataset, allowed):
    selected = [index for index, (_, label, _) in enumerate(dataset.samples) if label in allowed]
    if not selected:
        raise ValueError("No samples remain after filtering to the requested labels")
    return Subset(dataset, selected)


def _load_config(config):
    if isinstance(config, (str, Path)):
        path = Path(config)
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    result = deepcopy(config)
    if not isinstance(result.get("model"), dict) or not result["model"].get("name"):
        raise ValueError("config needs model.name")
    if not isinstance(result.get("train", {}), dict):
        raise ValueError("config.train must be a mapping")
    if not isinstance(result.get("data", {}), dict):
        raise ValueError("config.data must be a mapping")
    result.setdefault("seed", 0)
    return result


def _resolve_path(value, root):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def _config_fingerprint(config):
    encoded = json.dumps(_plain(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _new_run_name(model_name):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"{model_name}_{stamp}"


def _resolve_resume(resume, model_name, checkpoints_root):
    if resume is None:
        return None
    if str(resume).lower() == "auto":
        candidates = list(Path(checkpoints_root).glob(f"{model_name}_*/latest.pt"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint found for {model_name}")
        return max(candidates, key=lambda path: path.stat().st_mtime)
    path = Path(resume).expanduser()
    if path.is_dir():
        path = path / "latest.pt"
    if not path.is_absolute() and not path.is_file():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def _save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _load_or_create_meta(path, seed, device, *, resume):
    path = Path(path)
    if resume and path.is_file():
        with path.open(encoding="utf-8") as stream:
            meta = json.load(stream)
        meta.setdefault("resumed_at", []).append(_now())
        return meta
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return {
        "commit": _git_commit(),
        "seed": seed,
        "started_at": _now(),
        "ended_at": None,
        "host": platform.node(),
        "device": str(device),
        "gpu": gpu,
    }


def _git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _write_yaml(path, config):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(_plain(config), stream, sort_keys=False, allow_unicode=True)


def _write_json(path, data):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(_plain(data), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _write_train_log(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_predictions(path, output):
    probability_columns = [f"prob_{index:02d}" for index in range(NUM_CLASSES)]
    columns = ["sample_id", "split", "label", "pred", *probability_columns]
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for sample_id, label, prediction, probabilities in zip(
            output["sample_ids"], output["labels"], output["predictions"], output["probabilities"], strict=True
        ):
            row = {"sample_id": sample_id, "split": "val", "label": label, "pred": prediction}
            row.update({column: float(probability) for column, probability in zip(probability_columns, probabilities)})
            writer.writerow(row)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_epoch(model, loader, criterion, device, *, optimizer=None, collect=False):
    training = optimizer is not None
    model.train(training)
    numerator = 0.0
    denominator = 0.0
    labels = []
    predictions = []
    probabilities = []
    sample_ids = []

    for batch in loader:
        x = batch["x"].to(device, non_blocking=device.type == "cuda")
        mask = batch.get("mask")
        if mask is not None:
            mask = mask.to(device, non_blocking=device.type == "cuda")
        targets = batch["label"].to(device, dtype=torch.long, non_blocking=device.type == "cuda")
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x, mask)
            loss_sum = criterion(logits, targets)
            batch_weight = criterion.weight[targets].sum() if criterion.weight is not None else targets.numel()
            loss = loss_sum / batch_weight.clamp_min(torch.finfo(logits.dtype).eps)
            if training:
                loss.backward()
                optimizer.step()
        numerator += float(loss_sum.detach().cpu())
        denominator += float(batch_weight.detach().cpu())
        if collect or not training:
            probs = torch.softmax(logits.detach(), dim=1)
            labels.extend(targets.detach().cpu().tolist())
            predictions.extend(probs.argmax(dim=1).cpu().tolist())
            probabilities.extend(probs.cpu().tolist())
            sample_ids.extend(batch.get("sample_id", [""] * len(targets)))

    epoch_loss = numerator / denominator if denominator > 0 else 0.0
    if collect or not training:
        return epoch_loss, {
            "labels": labels,
            "predictions": predictions,
            "probabilities": probabilities,
            "sample_ids": sample_ids,
        }
    return epoch_loss


def _calculate_metrics(output, loss):
    labels = output["labels"]
    predictions = output["predictions"]
    probabilities = np.asarray(output["probabilities"], dtype=np.float64)
    matrix = confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))
    per_class_f1 = f1_score(labels, predictions, labels=range(NUM_CLASSES), average=None, zero_division=0)
    per_class = {
        letter: {"f1": float(per_class_f1[index]), "support": int(matrix[index].sum())}
        for index, letter in enumerate(LETTERS)
    }
    pairs = {
        f"{left}/{right}": {
            f"{left}_as_{right}": int(matrix[LABEL_ID[left], LABEL_ID[right]]),
            f"{right}_as_{left}": int(matrix[LABEL_ID[right], LABEL_ID[left]]),
        }
        for left, right in CONFUSABLE_PAIRS
    }
    return {
        "loss": float(loss),
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "macro_f1": float(f1_score(labels, predictions, labels=range(NUM_CLASSES), average="macro", zero_division=0)),
        "per_class": per_class,
        "pairs": pairs,
        "ece": _expected_calibration_error(labels, probabilities),
    }


def _expected_calibration_error(labels, probabilities, bins=15):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    confidences = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == np.asarray(labels)
    error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        inside = (confidences >= lower) & (
            (confidences < upper) if index < bins - 1 else (confidences <= upper)
        )
        if inside.any():
            error += inside.mean() * abs(float(correct[inside].mean()) - float(confidences[inside].mean()))
    return float(error)


def _build_optimizer(model, settings):
    name = str(settings.get("optimizer", "Adam")).lower()
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    if name not in optimizers:
        raise ValueError(f"Unsupported optimizer: {settings.get('optimizer')}")
    learning_rate = float(settings.get("learning_rate", 1e-3))
    weight_decay = float(settings.get("weight_decay", 0.0))
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative")
    return optimizers[name](model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def _labels_for_dataset(dataset):
    if isinstance(dataset, Subset):
        parent = _labels_for_dataset(dataset.dataset)
        return [parent[int(index)] for index in dataset.indices]
    if isinstance(dataset, ImageDataset):
        return dataset.rows["label"].astype(int).tolist()
    if isinstance(dataset, LandmarkSequenceDataset):
        return [int(sample[1]) for sample in dataset.samples]
    if hasattr(dataset, "targets"):
        return [int(value) for value in dataset.targets]
    return [int(dataset[index]["label"]) for index in range(len(dataset))]


def _filter_labels(dataset, allowed):
    selected = [index for index, (_, label, _) in enumerate(dataset.samples) if label in allowed]
    if not selected:
        raise ValueError("No samples remain after filtering to the requested labels")
    return Subset(dataset, selected)


def _load_config(config):
    if isinstance(config, (str, Path)):
        path = Path(config)
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    result = deepcopy(config)
    if not isinstance(result.get("model"), dict) or not result["model"].get("name"):
        raise ValueError("config needs model.name")
    if not isinstance(result.get("train", {}), dict):
        raise ValueError("config.train must be a mapping")
    if not isinstance(result.get("data", {}), dict):
        raise ValueError("config.data must be a mapping")
    result.setdefault("seed", 0)
    return result


def _resolve_path(value, root):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def _config_fingerprint(config):
    encoded = json.dumps(_plain(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _new_run_name(model_name):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"{model_name}_{stamp}"


def _resolve_resume(resume, model_name, checkpoints_root):
    if resume is None:
        return None
    if str(resume).lower() == "auto":
        candidates = list(Path(checkpoints_root).glob(f"{model_name}_*/latest.pt"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint found for {model_name}")
        return max(candidates, key=lambda path: path.stat().st_mtime)
    path = Path(resume).expanduser()
    if path.is_dir():
        path = path / "latest.pt"
    if not path.is_absolute() and not path.is_file():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def _save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _load_or_create_meta(path, seed, device, *, resume):
    path = Path(path)
    if resume and path.is_file():
        with path.open(encoding="utf-8") as stream:
            meta = json.load(stream)
        meta.setdefault("resumed_at", []).append(_now())
        return meta
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return {
        "commit": _git_commit(),
        "seed": seed,
        "started_at": _now(),
        "ended_at": None,
        "host": platform.node(),
        "device": str(device),
        "gpu": gpu,
    }


def _git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _write_yaml(path, config):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(_plain(config), stream, sort_keys=False, allow_unicode=True)


def _write_json(path, data):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(_plain(data), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _write_train_log(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_predictions(path, output):
    probability_columns = [f"prob_{index:02d}" for index in range(NUM_CLASSES)]
    columns = ["sample_id", "split", "label", "pred", *probability_columns]
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for sample_id, label, prediction, probabilities in zip(
            output["sample_ids"], output["labels"], output["predictions"], output["probabilities"], strict=True
        ):
            row = {"sample_id": sample_id, "split": "val", "label": label, "pred": prediction}
            row.update({column: float(probability) for column, probability in zip(probability_columns, probabilities)})
            writer.writerow(row)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML training config")
    parser.add_argument("--seed", type=int, help="Override the config seed")
    parser.add_argument("--run-name", help="Optional unique name for this run")
    parser.add_argument("--device", help="Device, for example cpu or cuda")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        help="Resume from a checkpoint file/directory, or use the latest for this model",
    )
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    run_dir = run_training(
        config,
        run_name=args.run_name,
        resume=args.resume,
        device=args.device,
    )
    print(f"Run artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
