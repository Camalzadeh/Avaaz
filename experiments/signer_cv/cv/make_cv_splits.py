import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

AVAAZ = Path(sys.argv[1])
SIGNERS = Path(sys.argv[2])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
split = {r["sample_id"]: r["split"] for r in csv.DictReader(open(AVAAZ / "data/splits/kaggle.csv", encoding="utf-8"))}
order = list(split)
label = {r["sample_id"]: r["label"] for r in csv.DictReader(open(AVAAZ / "data/processed/manifest.csv", encoding="utf-8")) if r["source"] == "kaggle"}
sig = {r["sample_id"]: r for r in csv.DictReader(open(SIGNERS, encoding="utf-8"))}
near = {r["sample_id"]: r["group_id"] for r in csv.DictReader(open(AVAAZ / "data/processed/near_dups.csv", encoding="utf-8"))}
pool = [s for s in order if split[s] in ("train", "val")]
y = np.array([label[s] for s in pool])
groups = {
    "grp": np.array([sig[s]["signer_group"] for s in pool]),
    "rnd": np.array([near.get(s, "solo_" + s) for s in pool]),
}
report = {"pool": len(pool)}
for name, g in groups.items():
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(pool)), y, g)
    for k, (_, val_idx) in enumerate(folds):
        val = {pool[i] for i in val_idx}
        with open(OUT / f"{name}{k}.csv", "w", encoding="utf-8", newline="") as h:
            w = csv.writer(h, lineterminator="\n")
            w.writerow(["sample_id", "split"])
            for s in order:
                w.writerow([s, "test" if split[s] == "test" else ("val" if s in val else "train")])
        train_signers = {sig[s]["signer_id"] for s in pool if s not in val}
        train_groups = {sig[s]["signer_group"] for s in pool if s not in val}
        seen_id = sum(sig[s]["signer_id"] in train_signers for s in val) / len(val)
        seen_grp = sum(sig[s]["signer_group"] in train_groups for s in val) / len(val)
        classes = len({label[s] for s in val})
        report[f"{name}{k}"] = {"val": len(val), "classes": classes, "val_seen_signer_id": round(seen_id, 3), "val_seen_group": round(seen_grp, 3)}
print(json.dumps(report, indent=1))
json.dump(report, open(OUT / "report.json", "w"), indent=1)
