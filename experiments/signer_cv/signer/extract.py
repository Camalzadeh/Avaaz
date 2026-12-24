import csv
import json
import os
import struct
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

RAW = Path(sys.argv[1])
MANIFEST = Path(sys.argv[2])
OUT = Path(sys.argv[3])
WORKERS = int(os.environ.get("WORKERS", 8))
LIMIT = int(os.environ.get("LIMIT", 0))
VIDEO_FRAMES = 5
MAX_SIDE = 800

_models = {}


def models():
    if not _models:
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
        torch.set_num_threads(2)
        _models["mtcnn"] = MTCNN(keep_all=True, device="cpu", post_process=True)
        _models["net"] = InceptionResnetV1(pretrained="vggface2").eval()
    return _models


def exif_info(img):
    info = {}
    try:
        exif = img.getexif()
        for tag, key in ((271, "make"), (272, "model"), (305, "software"), (306, "datetime")):
            if tag in exif:
                info[key] = str(exif[tag]).strip("\x00 ")
        sub = exif.get_ifd(0x8769)
        if 36867 in sub:
            info["datetime_original"] = str(sub[36867]).strip("\x00 ")
        if 274 in exif:
            info["orientation"] = int(exif[274])
    except Exception as error:
        info["exif_error"] = type(error).__name__
    return info


def mp4_info(path):
    info = {}
    try:
        with open(path, "rb") as handle:
            data_size = os.path.getsize(path)
            offset = 0
            while offset < data_size:
                handle.seek(offset)
                header = handle.read(16)
                if len(header) < 8:
                    break
                size, kind = struct.unpack(">I4s", header[:8])
                head = 8
                if size == 1:
                    size = struct.unpack(">Q", header[8:16])[0]
                    head = 16
                elif size == 0:
                    size = data_size - offset
                if kind == b"moov":
                    handle.seek(offset + head)
                    moov = handle.read(min(size - head, 8_000_000))
                    position = moov.find(b"mvhd")
                    if position >= 0:
                        version = moov[position + 4]
                        if version == 1:
                            created = struct.unpack(">Q", moov[position + 8:position + 16])[0]
                        else:
                            created = struct.unpack(">I", moov[position + 8:position + 12])[0]
                        info["created_1904"] = int(created)
                    for marker, key in ((b"com.android.version", "android"), (b"com.apple.quicktime.model", "apple_model"),
                                        (b"\xa9too", "tool"), (b"\xa9mod", "qt_model"), (b"\xa9xyz", "location")):
                        position = moov.find(marker)
                        if position >= 0:
                            chunk = moov[position + len(marker):position + len(marker) + 64]
                            text = "".join(chr(c) for c in chunk if 32 <= c < 127)
                            info[key] = text[:48]
                    for name in (b"vide", b"soun"):
                        info["has_" + name.decode()] = moov.find(name) >= 0
                    handler = moov.find(b"hdlr")
                    if handler >= 0:
                        chunk = moov[handler + 24:handler + 80]
                        info["handler"] = "".join(chr(c) for c in chunk if 32 <= c < 127)[:40]
                    info["moov_first"] = "mdat" not in info.get("_seen", "")
                info["_seen"] = info.get("_seen", "") + kind.decode("latin-1") + ","
                if size <= 0:
                    break
                offset += size
    except Exception as error:
        info["mp4_error"] = type(error).__name__
    return info


def scene_vector(rgb):
    from PIL import Image
    small = Image.fromarray(rgb).resize((12, 16), Image.BILINEAR)
    return np.asarray(small, dtype=np.float32).reshape(-1) / 255.0


def load_frames(row):
    from PIL import Image, ImageOps
    path = RAW / row["path"]
    meta = {"file_bytes": os.path.getsize(path)}
    frames = []
    if row["media"] == "image":
        with Image.open(path) as img:
            meta.update(exif_info(img))
            meta["raw_size"] = list(img.size)
            img = ImageOps.exif_transpose(img).convert("RGB")
            scale = MAX_SIDE / max(img.size)
            if scale < 1:
                img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
            frames.append(np.asarray(img))
    else:
        import cv2
        meta.update(mp4_info(path))
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        meta["raw_size"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        for index in np.linspace(0, total - 1, VIDEO_FRAMES).round().astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            scale = MAX_SIDE / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
            frames.append(frame)
        cap.release()
    meta.pop("_seen", None)
    return frames, meta


def process(row):
    import torch
    from PIL import Image
    from facenet_pytorch.models.utils.detect_face import extract_face
    m = models()
    result = {"sample_id": row["sample_id"], "ok": False}
    try:
        frames, meta = load_frames(row)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"[:200]
        return result, None, None, None
    result.update(meta)
    if not frames:
        result["error"] = "no frames"
        return result, None, None, None
    scene = scene_vector(frames[len(frames) // 2])
    crops, probs, boxes = [], [], []
    for frame in frames:
        pil = Image.fromarray(frame)
        found, prob = m["mtcnn"].detect(pil)
        if found is None:
            continue
        areas = (found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])
        best = int(np.argmax(areas))
        if prob[best] < 0.9:
            continue
        box = found[best]
        crops.append(extract_face(pil, box, image_size=160, margin=20))
        probs.append(float(prob[best]))
        h, w = frame.shape[:2]
        boxes.append([box[0] / w, box[1] / h, box[2] / w, box[3] / h])
        result["faces_in_frame"] = max(result.get("faces_in_frame", 0), int((prob > 0.9).sum()))
    result["ok"] = True
    result["n_frames_read"] = len(frames)
    result["n_face_frames"] = len(crops)
    if not crops:
        return result, None, scene, None
    batch = torch.stack([(c - 127.5) / 128.0 for c in crops])
    with torch.no_grad():
        emb = m["net"](batch).numpy()
    mean = emb.mean(0)
    mean /= np.linalg.norm(mean) + 1e-9
    result["face_prob"] = float(np.mean(probs))
    box = np.mean(boxes, 0)
    result["face_box"] = [round(float(v), 4) for v in box]
    result["face_area"] = float((box[2] - box[0]) * (box[3] - box[1]))
    thumb = crops[len(crops) // 2].permute(1, 2, 0).clamp(0, 255).byte().numpy()
    return result, mean.astype(np.float32), scene, thumb


def main():
    rows = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8")) if r["source"] == "kaggle"]
    if LIMIT:
        step = max(1, len(rows) // LIMIT)
        rows = rows[::step][:LIMIT]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "faces").mkdir(exist_ok=True)
    start = time.time()
    metas, ids, embs, scenes, has_face = [], [], [], [], []
    with get_context("spawn").Pool(WORKERS) as pool:
        for index, (meta, emb, scene, thumb) in enumerate(pool.imap(process, rows, chunksize=8)):
            metas.append(meta)
            ids.append(meta["sample_id"])
            has_face.append(emb is not None)
            embs.append(emb if emb is not None else np.zeros(512, np.float32))
            scenes.append(scene if scene is not None else np.zeros(576, np.float32))
            if thumb is not None:
                from PIL import Image
                Image.fromarray(thumb).resize((96, 96)).save(OUT / "faces" / f"{meta['sample_id']}.jpg", quality=85)
            if (index + 1) % 500 == 0:
                rate = (index + 1) / (time.time() - start)
                print(f"{index + 1}/{len(rows)} faces {sum(has_face)} {rate:.1f}/s eta {(len(rows) - index - 1) / rate / 60:.1f} min", flush=True)
    np.savez_compressed(OUT / "features.npz", ids=np.array(ids), emb=np.stack(embs), scene=np.stack(scenes), has_face=np.array(has_face))
    with open(OUT / "meta.jsonl", "w", encoding="utf-8") as handle:
        for meta in metas:
            handle.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print("done", len(rows), "faces", sum(has_face), "min", round((time.time() - start) / 60, 1), flush=True)


if __name__ == "__main__":
    main()
