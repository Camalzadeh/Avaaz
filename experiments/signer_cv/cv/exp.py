"""Post-defense experiments for Avaaz (validation split only, the test split is never read).

The repo code is imported unchanged; variants are injected by subclassing and patching from here.
Cross-validation: SPLIT_FILE points at a fold split (train/val/test columns, test rows are never loaded)
and RUN_PREFIX names the run (e.g. cv_grp0_).
Usage: python exp.py train <exp> <seed> | extract <tag> [seed] | trainval <run> | diag <run> <existing|future>
       | cache  (decode train/val RGB once into CACHE; set CACHE for every later command)
"""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(os.environ.get("AVAAZ_ROOT", "/data/teams/team11/Avaaz"))
FUT = Path(os.environ.get("FUT", "/data/teams/team11/future"))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import avaaz.train as T
from avaaz.data import datasets as DS
from avaaz.data import landmark_sequences as LS
from avaaz.data.landmarks import normalize_landmarks, resample_landmarks
from avaaz.evaluation import macro_f1_for_present_classes
from avaaz.labels import LABEL_ID, STATIC
from avaaz.models.landmark_gru import LandmarkGRU

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
import cv2

cv2.setNumThreads(1)
SMOKE = os.environ.get("SMOKE") == "1"
RUNS, CKPT, FEATS, DIAG, EXIST = (FUT / d for d in ("runs", "checkpoints", "feats", "diag", "existing"))
LM_KAGGLE = ROOT / "data/landmarks/kaggle"
V = {"max_gap": None, "static_repeat": False, "velocity": False}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE = Path(os.environ["CACHE"]) if os.environ.get("CACHE") else None
RGB_WORKERS = os.environ.get("RGB_WORKERS")
LM_WORKERS = int(os.environ.get("LM_WORKERS", 2))
CROP_SIDE = 256


def cut_gaps(xyz, present, score, max_gap):
    """Undo interpolation for gaps longer than max_gap (interpolated frames: present and score 0)."""
    xyz, present = xyz.copy(), present.copy()
    interp = present & (score == 0)
    for hand in range(present.shape[1]):
        column, t, n = interp[:, hand], 0, len(interp)
        while t < n:
            if not column[t]:
                t += 1
                continue
            start = t
            while t < n and column[t]:
                t += 1
            if t - start > max_gap:
                present[start:t, hand] = False
                xyz[start:t, hand] = 0
    return xyz, present


class LmDS(LS.LandmarkSequenceDataset):
    def __getitem__(self, index):
        sample_id, label, path = self.samples[index]
        with np.load(path, allow_pickle=False) as data:
            xyz, present, score = data["xyz"], data["present"], data["score"]
            fps = float(data["fps"])
        if V["max_gap"] is not None and fps > 0:
            xyz, present = cut_gaps(xyz, present, score, V["max_gap"])
        xyz = normalize_landmarks(xyz, present)
        if self.training:
            rng = np.random.default_rng([self.seed, torch.randint(2**31, ()).item()])
            if V["static_repeat"] and len(xyz) == 1:
                n = int(rng.integers(8, self.max_frames + 1))
                if V["static_repeat"] == "mix" and rng.random() < 0.5:
                    n = 1
                xyz, present, score = (np.repeat(a, n, axis=0) for a in (xyz, present, score))
            xyz, present, score = self.augmentation(xyz, present, score, fps, rng=rng)
        if len(xyz) > self.max_frames:
            xyz, _, _ = resample_landmarks(xyz, present, score, fps, self.max_frames)
        x = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32))
        if V["velocity"]:
            x = torch.cat([x, torch.diff(x, dim=0, prepend=x[:1])], dim=-1)
        return {"x": x, "mask": torch.ones(len(x), dtype=torch.bool), "label": label, "sample_id": sample_id}


def hand_box(sample_id, width, height, pad=1.4):
    """One square box around every detected hand point of the clip, or None (use the full frame)."""
    path = LM_KAGGLE / f"{sample_id}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        xyz, present = data["xyz"], data["present"]
    points = np.clip(xyz[present][..., :2].reshape(-1, 2), 0, 1)
    if not len(points):
        return None
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    cx, cy = (x0 + x1) / 2 * width, (y0 + y1) / 2 * height
    side = int(round(max((x1 - x0) * width, (y1 - y0) * height, 24) * pad))
    bw, bh = min(side, width), min(side, height)
    left = min(max(int(round(cx - bw / 2)), 0), width - bw)
    top = min(max(int(round(cy - bh / 2)), 0), height - bh)
    return left, top, bw, bh


def fit_side(frame, side):
    """Shrink so the longer side is at most ``side`` (INTER_AREA, the resize preprocess_rgb uses)."""
    height, width = frame.shape[:2]
    scale = side / max(height, width)
    if scale >= 1:
        return frame
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def fit_full(frame, image_size=224):
    """The exact resize preprocess_rgb does, so preprocess_rgb on the cached frame is a no-op resize."""
    height, width = frame.shape[:2]
    scale = min(image_size / width, image_size / height)
    size = (max(1, min(image_size, int(round(width * scale)))), max(1, min(image_size, int(round(height * scale)))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class CropDS(DS.ImageDataset):
    def raw_frames(self, row):
        path = str(row["path"])
        if row["media"] == "video":
            return DS._read_video_frames(self._kaggle_path(path), self.frames_per_video)
        if row["source"] == "azslfs" or "::" in path:
            return [DS._decode_image(DS._read_zip_member(path, self.azslfs_zip))]
        return [DS._decode_image(self._kaggle_path(path).read_bytes())]

    def crop(self, row, frames):
        height, width = frames[0].shape[:2]
        box = hand_box(str(row["sample_id"]), width, height) if row["source"] == "kaggle" else None
        if box is None:
            return frames
        left, top, bw, bh = box
        return [frame[top:top + bh, left:left + bw] for frame in frames]

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        sample_id, video = str(row["sample_id"]), row["media"] == "video"
        cached = CACHE / "crop" / f"{sample_id}.npy" if CACHE is not None else None
        if cached is not None and cached.is_file():
            frames = list(np.load(cached))
        else:
            frames = self.crop(row, self.raw_frames(row))
        if self.augment:
            frames = DS._augment_rgb_clip(frames)
        x = torch.stack([DS.preprocess_rgb(frame, self.image_size) for frame in frames])
        if video:
            return {"x": x, "mask": torch.ones(len(frames), dtype=torch.bool),
                    "label": int(row["label"]), "sample_id": sample_id}
        return {"x": x[0], "label": int(row["label"]), "sample_id": sample_id}


class FullCacheDS(DS.ImageDataset):
    """Full frames from the cache, for evaluating the paper's full-frame ResNet18 (no augmentation)."""

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        sample_id, video = str(row["sample_id"]), row["media"] == "video"
        cached = CACHE / "full" / f"{sample_id}.npy"
        if not cached.is_file():
            return super().__getitem__(index)
        frames = list(np.load(cached))
        if self.augment:
            frames = DS._augment_rgb_clip(frames)
        x = torch.stack([DS.preprocess_rgb(frame, self.image_size) for frame in frames])
        if video:
            return {"x": x, "mask": torch.ones(len(frames), dtype=torch.bool),
                    "label": int(row["label"]), "sample_id": sample_id}
        return {"x": x[0], "label": int(row["label"]), "sample_id": sample_id}


_CACHE_DS = None


def _cache_one(index):
    row = _CACHE_DS.rows.iloc[index]
    sample_id = str(row["sample_id"])
    crop_out, full_out = CACHE / "crop" / f"{sample_id}.npy", CACHE / "full" / f"{sample_id}.npy"
    if crop_out.is_file() and full_out.is_file():
        return 0
    try:
        frames = _CACHE_DS.raw_frames(row)
    except Exception as error:
        print(f"cache skip {sample_id}: {error}", flush=True)
        return 0
    crops = [fit_side(frame, CROP_SIDE) for frame in _CACHE_DS.crop(row, frames)]
    np.save(crop_out, np.stack(crops))
    np.save(full_out, np.stack([fit_full(frame) for frame in frames]))
    return 1


def cmd_cache():
    """Decode every train/val Kaggle sample once: hand crop (longer side <= 256) and full frame (224 fit)."""
    global _CACHE_DS
    import multiprocessing

    for sub in ("crop", "full"):
        (CACHE / sub).mkdir(parents=True, exist_ok=True)
    config = load_yaml(ROOT / "configs/rgb_resnet18_kaggle.yaml")
    for split in ("train", "val"):
        datasets, _ = rgb_datasets(config, splits=(split,))
        _CACHE_DS = datasets[split]
        count = min(48, len(_CACHE_DS)) if SMOKE else len(_CACHE_DS)
        with multiprocessing.get_context("fork").Pool(int(os.environ.get("CACHE_PROCS", 4))) as pool:
            done = sum(pool.imap_unordered(_cache_one, range(count), chunksize=16))
        print(f"cache {split}: {count} samples, {done} new", flush=True)


class FeatDS(Dataset):
    def __init__(self, path):
        self.rows = torch.load(path, weights_only=False)
        self.targets = [row[1] for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sample_id, label, features = self.rows[index]
        return {"x": features.float(), "mask": torch.ones(len(features), dtype=torch.bool),
                "label": label, "sample_id": sample_id}


class GRUIn(LandmarkGRU):
    def __init__(self, input_size, hidden_size=128, dropout=0.2):
        super().__init__(hidden_size=hidden_size, dropout=dropout)
        self.gru = nn.GRU(input_size, hidden_size, 1, batch_first=True)


class FrameMLP(nn.Module):
    """Per-frame MLP, logits averaged over real frames: the 'no order' cell of the 2x2 design."""

    def __init__(self, input_size, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 32),
        )

    def forward(self, x, mask=None):
        logits = self.net(x.flatten(start_dim=2))
        if mask is None:
            return logits.mean(1)
        weight = mask.unsqueeze(-1).to(logits.dtype)
        return (logits * weight).sum(1) / weight.sum(1).clamp_min(1)


class LmTransformer(nn.Module):
    def __init__(self, input_size=126, d=64, heads=4, layers=2, max_len=64, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(input_size, d)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 32))

    def forward(self, x, mask=None):
        features = x.flatten(start_dim=2)
        batch, frames, _ = features.shape
        if mask is None:
            mask = torch.ones(batch, frames, dtype=torch.bool, device=x.device)
        hidden = self.enc(self.inp(features) + self.pos[:, :frames], src_key_padding_mask=~mask)
        weight = mask.unsqueeze(-1).to(hidden.dtype)
        return self.head((hidden * weight).sum(1) / weight.sum(1).clamp_min(1))


_original_build = T.build_model


def build_model(config):
    name = config.get("name")
    if name == "gru_in":
        return GRUIn(config["input_size"], config.get("hidden_size", 128), config.get("dropout", 0.2))
    if name == "frame_mlp":
        return FrameMLP(config["input_size"], config.get("dropout", 0.2))
    if name == "lm_transformer":
        return LmTransformer(config.get("input_size", 126))
    return _original_build(config)


T.build_model = build_model
T.LandmarkSequenceDataset = LmDS

LM = {"base": "configs/landmark_gru.yaml", "kind": "lm"}
EXPS = {
    "gru_maxgap0": {**LM, "V": {"max_gap": 0}},
    "gru_maxgap5": {**LM, "V": {"max_gap": 5}},
    "gru_maxgap10": {**LM, "V": {"max_gap": 10}},
    "gru_static_repeat": {**LM, "V": {"static_repeat": True}},
    "gru_static_mix": {**LM, "V": {"static_repeat": "mix"}},
    "gru_velocity": {**LM, "V": {"velocity": True}, "model": {"name": "gru_in", "input_size": 252}},
    "lm_frame_mlp": {**LM, "model": {"name": "frame_mlp", "input_size": 126}},
    "lm_transformer": {**LM, "model": {"name": "lm_transformer", "input_size": 126},
                       "train": {"learning_rate": 0.0005}},
    "resnet18_handcrop": {"base": "configs/rgb_resnet18_kaggle.yaml", "kind": "rgb",
                          "train": {"num_workers": 5}},
    "resnet18_full": {"base": "configs/rgb_resnet18_kaggle.yaml", "kind": "rgbfull",
                      "train": {"num_workers": 5}},
    "gru_base": {**LM},
    "frozen_avg": {**LM, "kind": "feat", "feats": "frozen", "model": {"name": "frame_mlp", "input_size": 512}},
    "frozen_gru": {**LM, "kind": "feat", "feats": "frozen", "model": {"name": "gru_in", "input_size": 512}},
    "ft_avg": {**LM, "kind": "feat", "feats": "ft", "model": {"name": "frame_mlp", "input_size": 512}},
    "ft_gru": {**LM, "kind": "feat", "feats": "ft", "model": {"name": "gru_in", "input_size": 512}},
}


def load_yaml(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def shrink(dataset, n=48):
    return Subset(dataset, list(range(min(n, len(dataset))))) if SMOKE else dataset


def make_config(exp, seed):
    spec = EXPS[exp]
    config = load_yaml(ROOT / spec["base"])
    config["seed"] = seed
    if "model" in spec:
        config["model"] = dict(spec["model"])
    config.setdefault("train", {}).update(spec.get("train", {}))
    if os.environ.get("SPLIT_FILE"):
        if "split_files" in config["data"]:
            config["data"]["split_files"]["kaggle"] = os.environ["SPLIT_FILE"]
        else:
            config["data"]["split_file"] = os.environ["SPLIT_FILE"]
    if os.environ.get("KAGGLE_ROOT") and "kaggle_root" in config["data"]:
        config["data"]["kaggle_root"] = os.environ["KAGGLE_ROOT"]
    if spec["kind"] not in ("rgb", "rgbfull"):
        config["train"]["num_workers"] = LM_WORKERS
    elif RGB_WORKERS:
        config["train"]["num_workers"] = int(RGB_WORKERS)
    if SMOKE:
        config["train"]["epochs"] = 1
    config["experiment"] = {"name": exp, "V": spec.get("V", {}), "feats": spec.get("feats")}
    return config


def lm_datasets(config, seed, splits=("train", "val")):
    plain = copy.deepcopy(config)
    plain["model"] = {"name": "landmark_gru"}
    plain.pop("experiment", None)
    datasets, collate = T.build_datasets(plain, seed=seed, splits=splits)
    return datasets, collate


def rgb_datasets(config, splits=("train", "val"), full=False):
    T.ImageDataset = FullCacheDS if full else CropDS
    plain = copy.deepcopy(config)
    plain.pop("experiment", None)
    return T.build_datasets(plain, splits=splits)


def feat_tag(spec, seed):
    return "frozen" if spec["feats"] == "frozen" else f"ft{seed}"


def datasets_for(exp, config, seed):
    spec = EXPS[exp]
    V.update({"max_gap": None, "static_repeat": False, "velocity": False}, **spec.get("V", {}))
    if spec["kind"] == "lm":
        datasets, collate = lm_datasets(config, seed)
    elif spec["kind"] in ("rgb", "rgbfull"):
        datasets, collate = rgb_datasets(config, full=spec["kind"] == "rgbfull")
    else:
        tag = feat_tag(spec, seed)
        datasets = {split: FeatDS(FEATS / f"{tag}_{split}.pt") for split in ("train", "val")}
        collate = LS.collate_landmark_sequences
    return shrink(datasets["train"]), shrink(datasets["val"]), collate


def evaluate(model, dataset, collate, batch_size, workers):
    for part in (dataset, getattr(dataset, "dataset", None)):
        if part is not None and hasattr(part, "training"):
            part.training = False
        if part is not None and hasattr(part, "augment"):
            part.augment = False
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate)
    loss, out = T._run_epoch(model, loader, nn.CrossEntropyLoss(weight=torch.ones(32, device=DEVICE), reduction="sum"), DEVICE, collect=True)
    labels, preds = np.asarray(out["labels"]), np.asarray(out["predictions"])
    return {"n": int(len(labels)), "ce": float(loss), "acc": float((labels == preds).mean()),
            "macro_f1": float(macro_f1_for_present_classes(labels.tolist(), preds.tolist()))}


def train_val_eval(model_config, checkpoint, train_ds, val_ds, collate, out, rgb):
    if out.is_file():
        return
    model = T.build_model(model_config).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=False)["model_state_dict"])
    batch, workers = (8, int(RGB_WORKERS or 5)) if rgb else (64, LM_WORKERS)
    workers = int(os.environ.get("WORKERS", workers))
    result = {"note": "best checkpoint, eval mode, no augmentation, unweighted CE without label smoothing",
              "train": evaluate(model, train_ds, collate, batch, workers),
              "val": evaluate(model, val_ds, collate, batch, workers)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")


def finish_on_time(config, name, val_ds, collate, epochs_done):
    """Write metrics.json/preds.csv from best.pt when the time budget ended training before early stopping."""
    run_dir = RUNS / name
    model = T.build_model(config["model"]).to(DEVICE)
    best = torch.load(CKPT / name / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    for part in (val_ds, getattr(val_ds, "dataset", None)):
        if part is not None and hasattr(part, "augment"):
            part.augment = False
    workers = int(config["train"].get("num_workers", 2))
    loader = DataLoader(val_ds, batch_size=int(config["train"].get("batch_size", 8)), shuffle=False,
                        num_workers=workers, collate_fn=collate)
    loss, out = T._run_epoch(model, loader, nn.CrossEntropyLoss(weight=torch.ones(32, device=DEVICE)), DEVICE, collect=True)
    metrics = T.classification_metrics(out["labels"], out["predictions"], out["probabilities"])
    metrics.update({"loss": float(loss), "best_epoch": best["epoch"], "seed": config["seed"],
                    "stopped_by_time_budget_after_epoch": epochs_done})
    T._write_predictions(run_dir / "preds.csv", out)
    T._write_json(run_dir / "metrics.json", {"val": metrics})


def train_with_deadline(config, name, train_ds, val_ds, collate, deadline):
    """One epoch per call (resume from latest.pt); stop cleanly before the session time limit."""
    import time

    latest = CKPT / name / "latest.pt"
    epochs_done, per_epoch = 0, 0.0
    if latest.is_file():
        epochs_done = int(torch.load(latest, map_location="cpu", weights_only=False)["next_epoch"])
    while not (RUNS / name / "metrics.json").is_file():
        if epochs_done and time.time() + per_epoch * 1.2 > deadline:
            print(f"time budget: stopping after epoch {epochs_done}", flush=True)
            finish_on_time(config, name, val_ds, collate, epochs_done)
            return
        began = time.time()
        T.run_training(config, run_name=name, runs_dir=RUNS, checkpoints_dir=CKPT,
                       resume=str(latest) if latest.is_file() else None,
                       train_dataset=train_ds, val_dataset=val_ds, collate_fn=collate,
                       stop_after_epoch=epochs_done + 1)
        epochs_done += 1
        per_epoch = max(per_epoch, time.time() - began)
        print(f"epoch {epochs_done} took {(time.time() - began) / 60:.1f} min", flush=True)


def cmd_train(exp, seed):
    config = make_config(exp, seed)
    name = os.environ.get("RUN_PREFIX", "") + f"{exp}_s{seed}"
    run_dir = RUNS / name
    train_ds, val_ds, collate = datasets_for(exp, config, seed)
    if not (run_dir / "metrics.json").is_file():
        latest = CKPT / name / "latest.pt"
        if not latest.is_file():
            import shutil

            shutil.rmtree(run_dir, ignore_errors=True)
            shutil.rmtree(CKPT / name, ignore_errors=True)
        deadline = float(os.environ.get("DEADLINE", 0))
        if deadline:
            train_with_deadline(config, name, train_ds, val_ds, collate, deadline)
        else:
            T.run_training(config, run_name=name, runs_dir=RUNS, checkpoints_dir=CKPT,
                           resume=str(latest) if latest.is_file() else None,
                           train_dataset=train_ds, val_dataset=val_ds, collate_fn=collate)
    train_val_eval(config["model"], CKPT / name / "best.pt", train_ds, val_ds, collate,
                   run_dir / "train_eval.json", EXPS[exp]["kind"] in ("rgb", "rgbfull"))


def backbone_for(tag):
    from torchvision.models import ResNet18_Weights, resnet18

    if tag == "frozen":
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity()
        return net
    from avaaz.models.rgb import RGBResNet18

    model = RGBResNet18(pretrained=False)
    state = torch.load(CKPT / f"resnet18_handcrop_s{tag[2:]}" / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.frame_model.fc = nn.Identity()
    return model.frame_model


def cmd_extract(tag):
    FEATS.mkdir(parents=True, exist_ok=True)
    net = backbone_for(tag).to(DEVICE).eval()
    config = load_yaml(ROOT / "configs/rgb_resnet18_kaggle.yaml")
    for split in ("train", "val"):
        out = FEATS / f"{tag}_{split}.pt"
        if out.is_file():
            continue
        datasets, collate = rgb_datasets(config, splits=(split,))
        dataset = datasets[split]
        dataset.augment = False
        loader = DataLoader(shrink(dataset), batch_size=16, num_workers=int(RGB_WORKERS or 5), collate_fn=collate)
        rows = []
        with torch.no_grad():
            for batch in loader:
                mask = batch["mask"]
                features = net(batch["x"].to(DEVICE)[mask.to(DEVICE)]).half().cpu()
                start = 0
                for i, sample_id in enumerate(batch["sample_id"]):
                    count = int(mask[i].sum())
                    rows.append((sample_id, int(batch["label"][i]), features[start:start + count].clone()))
                    start += count
        torch.save(rows, str(out) + ".tmp")
        os.replace(str(out) + ".tmp", out)
        print(f"{tag} {split}: {len(rows)} samples")


def cmd_trainval(run):
    config = load_yaml(ROOT / "runs" / run / "config.yaml")
    rgb = config["model"]["name"] not in {"landmark_gru", "static_mlp"}
    if rgb:
        if CACHE is not None:
            T.ImageDataset = FullCacheDS
        datasets, collate = T.build_datasets(config, splits=("train", "val"))
    else:
        datasets, collate = lm_datasets(config, int(config.get("seed", 0)))
    train_val_eval(config["model"], ROOT / "checkpoints" / run / "best.pt",
                   shrink(datasets["train"]), shrink(datasets["val"]), collate,
                   EXIST / run / "train_eval.json", rgb)


def ece(probs, labels, bins=15):
    confidence, prediction = probs.max(1), probs.argmax(1)
    correct = (prediction == labels).astype(float)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            total += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(total)


def fit_temperature(logits, labels):
    logits, labels = torch.as_tensor(logits), torch.as_tensor(labels)
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp())


def softmax(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cmd_diag(run, where):
    run_dir = ROOT / "runs" / run if where == "existing" else RUNS / run
    checkpoint = (ROOT / "checkpoints" if where == "existing" else CKPT) / run / "best.pt"
    config = load_yaml(run_dir / "config.yaml")
    V.update({"max_gap": None, "static_repeat": False, "velocity": False})
    model = T.build_model(config["model"]).to(DEVICE).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=False)["model_state_dict"])
    datasets, _ = lm_datasets(config, 0, splits=("val",))
    dataset = shrink(datasets["val"], 200)
    items = [dataset[i] for i in range(len(dataset))]
    letters = {v: k for k, v in LABEL_ID.items()}

    def predict(sequences):
        out = []
        with torch.no_grad():
            for i in range(0, len(sequences), 128):
                batch = LS.collate_landmark_sequences(
                    [{"x": s, "mask": torch.ones(len(s), dtype=torch.bool), "label": 0, "sample_id": ""}
                     for s in sequences[i:i + 128]])
                out.append(model(batch["x"].to(DEVICE), batch["mask"].to(DEVICE)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 32))

    static_ids = {LABEL_ID[letter] for letter in STATIC}
    static = [it for it in items if len(it["x"]) == 1 and it["label"] in static_ids]
    dynamic = [it for it in items if len(it["x"]) > 1 and it["label"] not in static_ids]
    result = {"run": run, "n_val": len(items), "n_static": len(static), "n_dynamic": len(dynamic),
              "static_repeat": {}, "dynamic": {}}
    s_labels = np.array([it["label"] for it in static])
    for n in (1, 8, 16, 32, 64):
        pred = predict([it["x"].repeat(n, 1, 1, 1) for it in static]).argmax(1)
        result["static_repeat"][str(n)] = {
            "acc": float((pred == s_labels).mean()),
            "pred_dynamic_letter": float(np.mean([p not in static_ids for p in pred])),
        }
    d_labels = np.array([it["label"] for it in dynamic])
    rng = np.random.default_rng(0)
    variants = {
        "full": [it["x"] for it in dynamic],
        "middle_frame": [it["x"][len(it["x"]) // 2:len(it["x"]) // 2 + 1] for it in dynamic],
        "reversed": [it["x"].flip(0) for it in dynamic],
        "shuffled": [it["x"][torch.from_numpy(rng.permutation(len(it["x"])))] for it in dynamic],
    }
    for key, sequences in variants.items():
        pred = predict(sequences).argmax(1)
        result["dynamic"][key] = {"acc": float((pred == d_labels).mean())}
    pairs = {}
    for key in ("full", "reversed", "shuffled"):
        pred = predict(variants[key]).argmax(1)
        for truth, guess in zip(d_labels, pred):
            if truth != guess:
                pair = f"{letters[int(truth)]}->{letters[int(guess)]}"
                pairs.setdefault(key, {}).setdefault(pair, 0)
                pairs[key][pair] += 1
    result["dynamic_errors"] = {k: dict(sorted(v.items(), key=lambda kv: -kv[1])[:10]) for k, v in pairs.items()}

    logits = predict([it["x"] for it in items])
    labels = np.array([it["label"] for it in items])
    even, odd = np.arange(0, len(labels), 2), np.arange(1, len(labels), 2)
    t_even, t_odd = fit_temperature(logits[even], labels[even]), fit_temperature(logits[odd], labels[odd])
    t_all = fit_temperature(logits, labels)
    cv_probs = np.zeros_like(logits)
    cv_probs[odd] = softmax(logits[odd] / t_even)
    cv_probs[even] = softmax(logits[even] / t_odd)
    raw = softmax(logits)
    result["calibration"] = {
        "acc": float((raw.argmax(1) == labels).mean()),
        "mean_confidence_raw": float(raw.max(1).mean()),
        "ece_raw": ece(raw, labels),
        "temperature_all_val": t_all,
        "temperature_halves": [t_even, t_odd],
        "ece_temperature_2fold_cv": ece(cv_probs, labels),
        "mean_confidence_cv": float(cv_probs.max(1).mean()),
    }
    DIAG.mkdir(parents=True, exist_ok=True)
    (DIAG / f"{run}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["calibration"]))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "train":
        cmd_train(args[0], int(args[1]))
    elif command == "extract":
        cmd_extract(args[0])
    elif command == "trainval":
        cmd_trainval(args[0])
    elif command == "cache":
        cmd_cache()
    elif command == "diag":
        cmd_diag(args[0], args[1])
    else:
        raise SystemExit(f"unknown command {command}")
