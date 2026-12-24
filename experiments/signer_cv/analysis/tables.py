"""Print the matched-sample tables of RESULTS.md from analysis.json (output of analyze.py)."""
import json
import sys
from pathlib import Path

import numpy as np

DATA = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
VAL = [("lm_transformer", "Transformer (landmarks)"), ("resnet18_handcrop", "ResNet18, hand crop"),
       ("ft_gru", "GRU on fine-tuned crop features"), ("ft_avg", "Average of fine-tuned crop features"),
       ("gru_velocity", "GRU + velocity"), ("gru_maxgap10", "GRU, gaps > 10 frames left empty"),
       ("lm_frame_mlp", "Per-frame MLP (landmarks)"), ("frozen_gru", "GRU on frozen ImageNet features"),
       ("frozen_avg", "Average of frozen ImageNet features")]
CV = [("gru_base", "GRU (landmarks)"), ("lm_transformer", "Transformer (landmarks)"),
      ("resnet18_handcrop", "ResNet18, hand crop"), ("resnet18_full", "ResNet18, full frame")]


def ms(values):
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def pick(runs, part, key):
    return [run[part][key] for run in runs]


lines = [f"## Validation split, matched samples ({DATA['val_landmark_n']} samples with landmarks, 3 seeds)", "",
         "| Model | macro-F1 | accuracy | static F1 | dynamic F1 | motion-pair errors per seed | macro-F1 on all samples |",
         "|---|---|---|---|---|---|---|"]
for key, title in VAL:
    runs = DATA["val"][key]
    lines.append(f"| {title} | {ms(pick(runs, 'matched', 'f1'))} | {ms(pick(runs, 'matched', 'acc'))} | "
                 f"{np.mean(pick(runs, 'matched', 'f1_static')):.3f} | {np.mean(pick(runs, 'matched', 'f1_dynamic')):.3f} | "
                 f"{', '.join(str(v) for v in pick(runs, 'matched', 'pair_errors'))} | "
                 f"{np.mean(pick(runs, 'all', 'f1')):.3f} (n={runs[0]['all']['n']}) |")
lines += ["", "## 5-fold CV, matched samples (the samples every model of the fold could score)", "",
          "| Model | rnd macro-F1 | grp macro-F1 | drop | motion-pair errors rnd / grp |", "|---|---|---|---|---|"]
for key, title in CV:
    rnd, grp = DATA["cv"][key]["rnd"], DATA["cv"][key]["grp"]
    a, b = pick(rnd, "matched", "f1"), pick(grp, "matched", "f1")
    lines.append(f"| {title} | {ms(a)} | {ms(b)} | {np.mean(np.subtract(a, b)):.3f} | "
                 f"{sum(pick(rnd, 'matched', 'pair_errors'))} / {sum(pick(grp, 'matched', 'pair_errors'))} |")
lines += ["", "| Transformer − hand crop, per fold | rnd | grp |", "|---|---|---|"]
diff = {proto: np.subtract(pick(DATA["cv"]["lm_transformer"][proto], "matched", "f1"),
                           pick(DATA["cv"]["resnet18_handcrop"][proto], "matched", "f1")) for proto in ("rnd", "grp")}
lines.append(f"| mean ± std | {ms(diff['rnd'])} | {ms(diff['grp'])} |")
lines.append(f"| folds | {', '.join(f'{v:+.3f}' for v in diff['rnd'])} | {', '.join(f'{v:+.3f}' for v in diff['grp'])} |")
print("\n".join(lines))
