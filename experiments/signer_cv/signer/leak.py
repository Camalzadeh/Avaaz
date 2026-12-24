import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

OUT = Path(sys.argv[1])
SPLITS = Path(sys.argv[2])
RUNS = [Path(p) for p in sys.argv[3:]]
sig = {r["sample_id"]: r for r in csv.DictReader(open(OUT / "signer_ids.csv", encoding="utf-8"))}
split = {r["sample_id"]: r["split"] for r in csv.DictReader(open(SPLITS, encoding="utf-8"))}
train_signers = {sig[s]["signer_id"] for s, sp in split.items() if sp == "train" and s in sig}
train_groups = {sig[s]["signer_group"] for s, sp in split.items() if sp == "train" and s in sig}
val = [s for s, sp in split.items() if sp == "val"]
seen_s = {s: sig[s]["signer_id"] in train_signers for s in val}
seen_g = {s: sig[s]["signer_group"] in train_groups for s in val}
print("val", len(val), "seen_signer", sum(seen_s.values()), "seen_group", sum(seen_g.values()))
train_ids = [s for s, sp in split.items() if sp == "train"]
print("train signers", len(train_signers), "val signers", len({sig[s]["signer_id"] for s in val}), "val signers also in train", len({sig[s]["signer_id"] for s in val} & train_signers))
by_model = collections.defaultdict(list)
for run in RUNS:
    rows = list(csv.DictReader(open(run / "preds.csv", encoding="utf-8")))
    res = {}
    for name, mask in (("seen_signer", seen_s), ("unseen_signer", {k: not v for k, v in seen_s.items()}), ("unseen_group", {k: not v for k, v in seen_g.items()})):
        sel = [r for r in rows if mask.get(r["sample_id"])]
        y = [int(r["label"]) for r in sel]
        p = [int(r["pred"]) for r in sel]
        res[name] = (len(sel), float(np.mean(np.array(y) == np.array(p))) if sel else None, f1_score(y, p, average="macro") if sel else None)
    by_model[run.name.rsplit("_s", 1)[0]].append(res)
for model, items in by_model.items():
    line = {}
    for name in items[0]:
        n = items[0][name][0]
        acc = np.mean([it[name][1] for it in items])
        f1 = np.mean([it[name][2] for it in items])
        line[name] = f"n={n} acc={acc:.3f} f1={f1:.3f}"
    print(model, json.dumps(line))
