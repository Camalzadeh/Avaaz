import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster

ids, d, meta, qt = cluster.load()
f = np.load(cluster.OUT.parent / "out_face" / "features.npz")
fmeta = {}
for line in open(cluster.OUT.parent / "out_face" / "meta.jsonl", encoding="utf-8"):
    m = json.loads(line)
    fmeta[m["sample_id"]] = m
fid = list(f["ids"])
has = f["has_face"]
keep = [i for i in range(len(fid)) if has[i] and fmeta[fid[i]].get("face_prob", 0) > 0.97 and fmeta[fid[i]].get("face_area", 0) > 0.01]
print("faces", int(has.sum()), "good", len(keep), "media", collections.Counter(meta[fid[i]]["media"] for i in keep))
e = f["emb"][keep]
sim = e @ e.T
fine = {r["sample_id"]: r["cluster"] for r in csv.DictReader(open(cluster.OUT / "c03.csv", encoding="utf-8"))}
iu = np.triu_indices(len(keep), 1)
s = sim[iu]
same = np.array([fine[fid[keep[a]]] == fine[fid[keep[b]]] for a, b in zip(*iu)])
for lo, hi in [(-1, 0.3), (0.3, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]:
    m = (s >= lo) & (s < hi)
    print(f"sim {lo}-{hi}: pairs {m.sum()} same_fine_cluster {same[m].mean() if m.sum() else 0:.3f}")
pairs = [(s[k], fid[keep[a]], fid[keep[b]]) for k, (a, b) in enumerate(zip(*iu)) if 0.55 <= s[k] < 0.7 and not same[k]]
pairs.sort(reverse=True)
json.dump([[float(x), a, b] for x, a, b in pairs[:40]], open(cluster.OUT / "face_border.json", "w"))
print("border pairs", len(pairs))
