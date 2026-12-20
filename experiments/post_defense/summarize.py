import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1])
BASE = Path(sys.argv[2])
OUT = Path(sys.argv[3])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def kind_f1(val, kind):
    entry = (val.get("by_kind") or {}).get(kind)
    if isinstance(entry, dict):
        return entry.get("macro_f1")
    return None


def collect(runs_dir, names=None):
    groups = defaultdict(list)
    for metrics in sorted(Path(runs_dir).glob("*_s[0-9]/metrics.json")):
        name = metrics.parent.name
        exp = re.sub(r"_s\d$", "", name)
        if names is not None and exp not in names:
            continue
        val = load(metrics)["val"]
        row = {"f1": val["macro_f1"], "acc": val["accuracy"], "static": kind_f1(val, "static"),
               "dynamic": kind_f1(val, "dynamic"), "ece": val.get("ece"), "epoch": val.get("best_epoch")}
        te = metrics.parent / "train_eval.json"
        if te.is_file():
            t = load(te)
            row["train_acc"], row["train_f1"] = t["train"]["acc"], t["train"]["macro_f1"]
        groups[exp].append(row)
    return groups


def fmt(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values):.{digits}f}"


def table(groups, order=None):
    lines = ["| Təcrübə | seed | val macro-F1 | statik F1 | dinamik F1 | ECE | train acc | best epoch |",
             "|---|---|---|---|---|---|---|---|"]
    for exp in order or sorted(groups):
        if exp not in groups:
            continue
        rows = groups[exp]
        lines.append(f"| {exp} | {len(rows)} | {fmt([r['f1'] for r in rows])} | {fmt([r['static'] for r in rows])} | "
                     f"{fmt([r['dynamic'] for r in rows])} | {fmt([r['ece'] for r in rows])} | "
                     f"{fmt([r.get('train_acc') for r in rows])} | {fmt([r['epoch'] for r in rows], 0)} |")
    return "\n".join(lines)


baseline = collect(BASE, {"landmark_gru", "landmark_gru_big", "landmark_gru_no_ls", "rgb_resnet18_kaggle"})
future = collect(SRC / "runs")
parts = ["# Avaaz: müdafiədən sonrakı təcrübələr (yalnız validation)", "",
         "Bütün rəqəmlər Kaggle validation hissəsindədir (2 024 nümunə, ResNet18 üçün hamısı; skelet modelləri üçün əli tapılanlar). Test hissəsinə toxunulmayıb.", "",
         "## Köhnə baseline-lar (paperdəki run-lar)", "", table(baseline), "",
         "## Yeni təcrübələr", "", table(future), ""]

existing = SRC / "existing"
if existing.is_dir():
    parts += ["## Overfitting yoxlaması: köhnə run-lar, train vs val (augmentation-sız, eval rejimi)", "",
              "| Run | train acc | val acc | train F1 | val F1 | train CE | val CE |", "|---|---|---|---|---|---|---|"]
    for te in sorted(existing.glob("*/train_eval.json")):
        t = load(te)
        parts.append(f"| {te.parent.name} | {t['train']['acc']:.3f} | {t['val']['acc']:.3f} | {t['train']['macro_f1']:.3f} | "
                     f"{t['val']['macro_f1']:.3f} | {t['train']['ce']:.3f} | {t['val']['ce']:.3f} |")
    parts.append("")

diag = SRC / "diag"
if diag.is_dir():
    parts += ["## Uzunluq qısayolu: statik şəkli N dəfə təkrarlamaq (val statik nümunələr)", "",
              "| Run | N=1 acc | N=8 | N=16 | N=32 | N=64 | N=64-də dinamik hərf deyir |", "|---|---|---|---|---|---|---|"]
    diags = sorted(diag.glob("*.json"))
    for path in diags:
        d = load(path)["static_repeat"]
        parts.append(f"| {path.stem} | " + " | ".join(f"{d[n]['acc']:.3f}" for n in ("1", "8", "16", "32", "64"))
                     + f" | {d['64']['pred_dynamic_letter']:.3f} |")
    parts += ["", "## Dinamik hərflər: sıranı pozmaq (val video nümunələr)", "",
              "| Run | tam | orta kadr | tərsinə | qarışdırılmış |", "|---|---|---|---|---|"]
    for path in diags:
        d = load(path)["dynamic"]
        parts.append(f"| {path.stem} | {d['full']['acc']:.3f} | {d['middle_frame']['acc']:.3f} | "
                     f"{d['reversed']['acc']:.3f} | {d['shuffled']['acc']:.3f} |")
    parts += ["", "## Kalibrasiya: temperature scaling (val-ın yarısında T tap, o biri yarısında yoxla)", "",
              "| Run | acc | orta əminlik | ECE əvvəl | T | ECE sonra (2-fold) | orta əminlik sonra |", "|---|---|---|---|---|---|---|"]
    for path in diags:
        c = load(path)["calibration"]
        parts.append(f"| {path.stem} | {c['acc']:.3f} | {c['mean_confidence_raw']:.3f} | {c['ece_raw']:.3f} | "
                     f"{c['temperature_all_val']:.2f} | {c['ece_temperature_2fold_cv']:.3f} | {c['mean_confidence_cv']:.3f} |")
    parts.append("")

OUT.write_text("\n".join(parts), encoding="utf-8")
print(OUT)
