import collections
import csv
import hashlib
import json
import sys
from pathlib import Path
from PIL import Image
raw, manifest, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows = [r for r in csv.DictReader(open(manifest, encoding="utf-8")) if r["source"] == "kaggle" and r["media"] == "image"]
res = {}
for r in rows:
    with Image.open(raw / r["path"]) as im:
        q = getattr(im, "quantization", None) or {}
        key = hashlib.md5(json.dumps({k: list(v) for k, v in q.items()}).encode()).hexdigest()[:8]
        res[r["sample_id"]] = {"qt": key, "q0": int(q[0][0]) if q else -1, "progressive": bool(im.info.get("progressive")), "jfif": im.info.get("jfif_version"), "subsampling": getattr(im, "layers", None)}
json.dump(res, open(out, "w"))
c = collections.Counter(v["qt"] for v in res.values())
print("qt tables", len(c), c.most_common(12))
print("q0", collections.Counter(v["q0"] for v in res.values()).most_common(10))
print("prog", collections.Counter(v["progressive"] for v in res.values()))
