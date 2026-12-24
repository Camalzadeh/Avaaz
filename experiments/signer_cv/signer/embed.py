import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RAW = Path(sys.argv[1])
MANIFEST = Path(sys.argv[2])
LANDMARKS = Path(sys.argv[3])
OUT = Path(sys.argv[4])
LIMIT = int(os.environ.get("LIMIT", 0))
SHORT, LONG = 224, 294
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def hand_box(xyz, present, frame_index):
    if xyz is None:
        return None
    index = min(frame_index, len(xyz) - 1)
    points = xyz[index][present[index]].reshape(-1, 3) if present[index].any() else None
    if points is None:
        valid = present.any(axis=1)
        if not valid.any():
            return None
        points = xyz[valid][present[valid]].reshape(-1, 3)
    x0, y0 = points[:, 0].min(), points[:, 1].min()
    x1, y1 = points[:, 0].max(), points[:, 1].max()
    w, h = x1 - x0, y1 - y0
    pad = 0.3
    return [max(0.0, x0 - pad * w), max(0.0, y0 - pad * h), min(1.0, x1 + pad * w), min(1.0, y1 + pad * h)]


def to_tensor(img):
    w, h = img.size
    size = (SHORT, LONG) if h >= w else (LONG, SHORT)
    arr = np.asarray(img.convert("RGB").resize(size, Image.BILINEAR), np.float32) / 255.0
    arr = (arr - MEAN) / STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    if h < w:
        tensor = tensor.transpose(1, 2).flip(2)
    return tensor


def views(img, box):
    w, h = img.size
    full = to_tensor(img)
    if box is None:
        return full, full, None
    left, top, right, bottom = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    if right - left < 4 or bottom - top < 4:
        return full, full, None
    arr = np.asarray(img.convert("RGB")).copy()
    fill = arr.reshape(-1, 3).mean(0).astype(np.uint8)
    arr[top:bottom, left:right] = fill
    masked = to_tensor(Image.fromarray(arr))
    side = max(right - left, bottom - top)
    cx, cy = (left + right) // 2, (top + bottom) // 2
    crop = img.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)).convert("RGB").resize((224, 224), Image.BILINEAR)
    hand = (torch.from_numpy((np.asarray(crop, np.float32) / 255.0 - MEAN) / STD).permute(2, 0, 1))
    return masked, full, hand


class Samples(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import cv2
        row = self.rows[index]
        lm_path = LANDMARKS / f"{row['sample_id']}.npz"
        xyz = present = None
        if lm_path.exists():
            data = np.load(lm_path)
            xyz, present = data["xyz"], data["present"]
        frames = []
        try:
            if row["media"] == "image":
                frames.append((Image.open(RAW / row["path"]).convert("RGB"), 0))
            else:
                cap = cv2.VideoCapture(str(RAW / row["path"]))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                for frac in (0.25, 0.5, 0.75):
                    position = int(round(frac * (total - 1)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, position)
                    ok, frame = cap.read()
                    if ok:
                        frames.append((Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), position))
                cap.release()
        except Exception:
            frames = []
        masked, full, hand, hand_ok = [], [], [], []
        for img, position in frames:
            img.thumbnail((640, 640))
            box = hand_box(xyz, present, position) if xyz is not None else None
            m, f, h = views(img, box)
            masked.append(m)
            full.append(f)
            hand.append(h if h is not None else torch.zeros(3, 224, 224))
            hand_ok.append(h is not None)
        return index, masked, full, hand, hand_ok


def collate(batch):
    return batch


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", 12)))
    rows = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8")) if r["source"] == "kaggle"]
    if LIMIT:
        rows = rows[::max(1, len(rows) // LIMIT)][:LIMIT]
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
    n = len(rows)
    scene = np.zeros((n, 384), np.float32)
    full = np.zeros((n, 384), np.float32)
    hand = np.zeros((n, 384), np.float32)
    has_hand = np.zeros(n, bool)
    has_frame = np.zeros(n, bool)
    loader = torch.utils.data.DataLoader(Samples(rows), batch_size=16, num_workers=int(os.environ.get("WORKERS", 6)), collate_fn=collate)
    start = time.time()
    done = 0

    def embed(tensors):
        groups = {}
        for position, tensor in enumerate(tensors):
            groups.setdefault(tuple(tensor.shape), []).append(position)
        out = [None] * len(tensors)
        with torch.no_grad():
            for positions in groups.values():
                feats = model(torch.stack([tensors[p] for p in positions])).numpy()
                for p, feat in zip(positions, feats):
                    out[p] = feat
        return out

    for batch in loader:
        flat_m, flat_f, flat_h, owners, owners_h = [], [], [], [], []
        for index, masked, fulls, hands, ok in batch:
            for m, f, h, good in zip(masked, fulls, hands, ok):
                flat_m.append(m)
                flat_f.append(f)
                owners.append(index)
                if good:
                    flat_h.append(h)
                    owners_h.append(index)
        if flat_m:
            em, ef = embed(flat_m), embed(flat_f)
            acc = {}
            for owner, a, b in zip(owners, em, ef):
                acc.setdefault(owner, ([], []))
                acc[owner][0].append(a)
                acc[owner][1].append(b)
            for owner, (a, b) in acc.items():
                scene[owner] = np.mean(a, 0)
                full[owner] = np.mean(b, 0)
                has_frame[owner] = True
        if flat_h:
            eh = embed(flat_h)
            acc = {}
            for owner, a in zip(owners_h, eh):
                acc.setdefault(owner, []).append(a)
            for owner, a in acc.items():
                hand[owner] = np.mean(a, 0)
                has_hand[owner] = True
        done += len(batch)
        if done % 800 < 16:
            rate = done / (time.time() - start)
            print(f"{done}/{n} {rate:.1f}/s eta {(n - done) / rate / 60:.1f} min", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "dino.npz", ids=np.array([r["sample_id"] for r in rows]), scene=scene, full=full, hand=hand,
                        has_hand=has_hand, has_frame=has_frame)
    print("done", n, "frames", int(has_frame.sum()), "hands", int(has_hand.sum()), "min", round((time.time() - start) / 60, 1), flush=True)


if __name__ == "__main__":
    main()
