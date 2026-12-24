import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract as E

def one(row):
    from PIL import Image
    path = E.RAW / row["path"]
    info = {"sample_id": row["sample_id"], "letter": row["letter"], "media": row["media"], "path": row["path"]}
    try:
        if row["media"] == "image":
            with Image.open(path) as img:
                info.update(E.exif_info(img))
                info["raw_size"] = list(img.size)
        else:
            info.update(E.mp4_info(path))
            info.pop("_seen", None)
        info["file_bytes"] = path.stat().st_size
    except Exception as error:
        info["error"] = repr(error)[:150]
    return info

if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(E.MANIFEST, encoding="utf-8")) if r["source"] == "kaggle"]
    t = time.time()
    with Pool(12) as pool:
        out = pool.map(one, rows, chunksize=64)
    with open(E.OUT / "meta_all.jsonl", "w", encoding="utf-8") as h:
        for o in out:
            h.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(len(out), "errors", sum("error" in o for o in out), round(time.time() - t, 1), "s")
