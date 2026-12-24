import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

CV_RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
PRED_ROOT = Path(sys.argv[3])
LETTERS = ("A", "B", "C", "Ç", "D", "E", "Ə", "F", "G", "Ğ", "H", "X", "I", "İ", "J", "K",
           "Q", "L", "M", "N", "O", "Ö", "P", "R", "S", "Ş", "T", "U", "Ü", "V", "Y", "Z")
DYNAMIC = {"Ç", "D", "G", "K", "Ö", "Ü", "Y", "Z"}
PAIRS = [("C", "Ç"), ("O", "Ö"), ("U", "Ü"), ("Ş", "G")]
PAIR_IDS = {frozenset((LETTERS.index(a), LETTERS.index(b))) for a, b in PAIRS}


def load(path):
    rows = {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        if row["split"] == "val":
            rows[row["sample_id"]] = (int(row["label"]), int(row["pred"]))
    return rows


def kind_f1(y, p, letters):
    keep = np.isin(y, letters)
    return f1_score(y[keep], p[keep], labels=np.unique(y[keep]), average="macro", zero_division=0)


def scores(rows, ids):
    y = np.array([rows[i][0] for i in ids])
    p = np.array([rows[i][1] for i in ids])
    labels = sorted(set(y))
    dyn = [c for c in labels if LETTERS[c] in DYNAMIC]
    sta = [c for c in labels if LETTERS[c] not in DYNAMIC]
    pair = sum(1 for a, b in zip(y, p) if a != b and frozenset((a, b)) in PAIR_IDS)
    return {"n": len(ids), "f1": f1_score(y, p, labels=labels, average="macro", zero_division=0),
            "acc": float((y == p).mean()),
            "f1_static": kind_f1(y, p, sta),
            "f1_dynamic": kind_f1(y, p, dyn),
            "pair_errors": pair}


def find(name):
    for path in sorted(PRED_ROOT.glob(f"*/runs/{name}/preds.csv")):
        return path
    return None


report = {"val": {}, "cv": {}}
landmark_ids = None
for seed in range(3):
    rows = load(find(f"lm_transformer_s{seed}"))
    landmark_ids = set(rows) if landmark_ids is None else landmark_ids & set(rows)
landmark_ids = sorted(landmark_ids)
report["val_landmark_n"] = len(landmark_ids)

for model in ("lm_transformer", "resnet18_handcrop", "ft_gru", "ft_avg", "lm_frame_mlp",
              "frozen_avg", "frozen_gru", "gru_velocity", "gru_maxgap10"):
    per_seed = []
    for seed in range(3):
        path = find(f"{model}_s{seed}")
        if path is None:
            continue
        rows = load(path)
        ids = [i for i in landmark_ids if i in rows]
        per_seed.append({"all": scores(rows, sorted(rows)), "matched": scores(rows, ids)})
    report["val"][model] = per_seed

MODELS = ("gru_base", "lm_transformer", "resnet18_handcrop", "resnet18_full")
for proto in ("rnd", "grp"):
    for fold in range(5):
        runs = {m: load(CV_RUNS / f"cv_{proto}{fold}_{m}_s0" / "preds.csv") for m in MODELS}
        common = sorted(set.intersection(*(set(r) for r in runs.values())))
        for m in MODELS:
            report["cv"].setdefault(m, {}).setdefault(proto, []).append(
                {"all": scores(runs[m], sorted(runs[m])), "matched": scores(runs[m], common)})

OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")


def ms(values):
    return f"{np.mean(values):.3f} +- {np.std(values, ddof=1):.3f}"


print("VAL (3 seeds), landmark subset n =", report["val_landmark_n"])
for model, seeds in report["val"].items():
    if not seeds:
        continue
    for key in ("all", "matched"):
        f = [s[key]["f1"] for s in seeds]
        print(f"  {model:18s} {key:7s} n={seeds[0][key]['n']} F1 {ms(f)} acc {ms([s[key]['acc'] for s in seeds])}"
              f" st {ms([s[key]['f1_static'] for s in seeds])} dyn {ms([s[key]['f1_dynamic'] for s in seeds])}"
              f" pairs {[s[key]['pair_errors'] for s in seeds]}")
print("CV (5 folds, matched = intersection of 4 models)")
for m in MODELS:
    for proto in ("rnd", "grp"):
        folds = report["cv"][m][proto]
        for key in ("all", "matched"):
            print(f"  {m:18s} {proto} {key:7s} n~{int(np.mean([f[key]['n'] for f in folds]))}"
                  f" F1 {ms([f[key]['f1'] for f in folds])} acc {ms([f[key]['acc'] for f in folds])}"
                  f" st {ms([f[key]['f1_static'] for f in folds])} dyn {ms([f[key]['f1_dynamic'] for f in folds])}"
                  f" pairs {sum(f[key]['pair_errors'] for f in folds)}")
for m in MODELS:
    drops = [r["matched"]["f1"] - g["matched"]["f1"] for r, g in zip(report["cv"][m]["rnd"], report["cv"][m]["grp"])]
    print(f"  drop matched {m:18s} {ms(drops)} folds {[round(d, 3) for d in drops]}")
for proto in ("rnd", "grp"):
    diff = [t["matched"]["f1"] - h["matched"]["f1"] for t, h in zip(report["cv"]["lm_transformer"][proto], report["cv"]["resnet18_handcrop"][proto])]
    print(f"  transformer - handcrop {proto}: {ms(diff)} folds {[round(d, 3) for d in diff]}")
