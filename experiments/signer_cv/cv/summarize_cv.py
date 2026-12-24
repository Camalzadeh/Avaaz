import json
import sys
from pathlib import Path

import csv

import numpy as np

LETTERS = ("A", "B", "C", "Ç", "D", "E", "Ə", "F", "G", "Ğ", "H", "X", "I", "İ", "J", "K",
           "Q", "L", "M", "N", "O", "Ö", "P", "R", "S", "Ş", "T", "U", "Ü", "V", "Y", "Z")
PAIRS = [("C", "Ç"), ("O", "Ö"), ("U", "Ü"), ("Ş", "G")]
PAIR_IDS = {frozenset((LETTERS.index(a), LETTERS.index(b))) for a, b in PAIRS}


def pair_errors(run):
    count = 0
    for row in csv.DictReader(open(run / "preds.csv", encoding="utf-8")):
        a, b = int(row["label"]), int(row["pred"])
        count += a != b and frozenset((a, b)) in PAIR_IDS
    return count

RUNS = [Path(p) for p in sys.argv[1:-1]]
OUT = Path(sys.argv[-1])
MODELS = [("gru_base", "GRU (landmarks)"), ("lm_transformer", "Transformer (landmarks)"),
          ("resnet18_handcrop", "ResNet18, hand crop"), ("resnet18_full", "ResNet18, full frame")]


def load(model, proto, fold):
    for root in RUNS:
        run = root / f"cv_{proto}{fold}_{model}_s0"
        if (run / "metrics.json").is_file():
            m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["val"]
            te = run / "train_eval.json"
            train_acc = json.loads(te.read_text(encoding="utf-8"))["train"]["acc"] if te.is_file() else None
            return {"pairs": pair_errors(run), "f1": m["macro_f1"], "acc": m["accuracy"], "static": m["by_kind"]["static"]["macro_f1"],
                    "dynamic": m["by_kind"]["dynamic"]["macro_f1"], "train_acc": train_acc}
    return None


def ms(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1) if len(values) > 1 else 0:.3f} (n={len(values)})"


lines = ["# Signer-grouped vs near-dup-grouped 5-fold CV (Kaggle AzSL, train+val pool, test never loaded)", "",
         "grp = folds grouped by estimated signer_group (val signers never in train); rnd = folds grouped only by near-duplicate group (old protocol, ~85% of val signers seen in train).",
         "One seed per fold; mean ± std over folds.", "",
         "| Model | Protocol | macro-F1 | accuracy | static F1 | dynamic F1 | train acc | motion-pair errors (sum over folds) |", "|---|---|---|---|---|---|---|---|"]
summary = {}
for model, title in MODELS:
    for proto in ("rnd", "grp"):
        rows = [load(model, proto, k) for k in range(5)]
        summary[(model, proto)] = rows
        got = [r for r in rows if r]
        lines.append(f"| {title} | {proto} | {ms([r['f1'] for r in got])} | {ms([r['acc'] for r in got])} | "
                     f"{ms([r['static'] for r in got])} | {ms([r['dynamic'] for r in got])} | {ms([r['train_acc'] for r in got])} | {sum(r['pairs'] for r in got) if got else '-'} |")
lines += ["", "## Drop from rnd to grp (paired by fold index)", "", "| Model | macro-F1 drop | per fold | accuracy drop |", "|---|---|---|---|"]
for model, title in MODELS:
    pairs = [(a, b) for a, b in zip(summary[(model, "rnd")], summary[(model, "grp")]) if a and b]
    if not pairs:
        lines.append(f"| {title} | - | - | - |")
        continue
    d_f1 = [a["f1"] - b["f1"] for a, b in pairs]
    d_acc = [a["acc"] - b["acc"] for a, b in pairs]
    lines.append(f"| {title} | {np.mean(d_f1):.3f} | {', '.join(f'{v:.3f}' for v in d_f1)} | {np.mean(d_acc):.3f} |")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
