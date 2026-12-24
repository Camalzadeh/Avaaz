import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
split = {r["sample_id"]: r["split"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
sig = {r["sample_id"]: r for r in csv.DictReader(open(OUT / "signer_ids.csv", encoding="utf-8"))}
train_s = {sig[s]["signer_id"] for s, sp in split.items() if sp == "train"}
rng = np.random.default_rng(0)
KEEP = {r["sample_id"] for r in csv.DictReader(open(Path(sys.argv[3].split("=")[1].split(",")[0]) / "preds.csv", encoding="utf-8"))}
for spec in sys.argv[3:]:
    name, runs = spec.split("=")
    correct = {}
    for run in runs.split(","):
        for r in csv.DictReader(open(Path(run) / "preds.csv", encoding="utf-8")):
            correct.setdefault(r["sample_id"], []).append(r["label"] == r["pred"])
    ids = [s for s in correct if s in KEEP]
    c = np.array([np.mean(correct[s]) for s in ids])
    seen = np.array([sig[s]["signer_id"] in train_s for s in ids])
    signer = np.array([sig[s]["signer_id"] for s in ids])
    uniq = np.unique(signer)
    idx = {u: np.where(signer == u)[0] for u in uniq}
    diffs = []
    for _ in range(2000):
        pick = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        s, u = pick[seen[pick]], pick[~seen[pick]]
        diffs.append(c[s].mean() - c[u].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"{name}: gap {c[seen].mean() - c[~seen].mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n_unseen {(~seen).sum()}")
