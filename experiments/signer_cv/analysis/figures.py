import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(sys.argv[1])
ANALYSIS = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
OUT = Path(sys.argv[3])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

text = RESULTS.read_text(encoding="utf-8")
block = text.split("## Uzunluq")[1].split("## Dinamik")[0]
rows = {}
for line in block.splitlines():
    m = re.match(r"\| (\S+)_s(\d) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", line)
    if m:
        rows.setdefault(m.group(1), []).append([float(m.group(i)) for i in range(3, 8)])
series = [("landmark_gru", "GRU"), ("landmark_gru_big", "Big GRU"), ("lm_transformer", "Transformer"),
          ("gru_static_mix", "GRU, static mix"), ("lm_frame_mlp", "Per-frame MLP")]
markers = ["o", "s", "^", "D", "v"]
N = [1, 8, 16, 32, 64]
fig, ax = plt.subplots(figsize=(3.45, 2.2))
ends = []
for (key, label), color, marker in zip(series, C, markers):
    values = np.array(rows[key])
    mean, std = values.mean(0), values.std(0, ddof=1)
    ax.fill_between(N, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    ax.plot(N, mean, color=color, linewidth=1.6, marker=marker, markersize=4.5,
            markeredgecolor="white", markeredgewidth=0.6, label=label)
    ends.append([mean[-1], label])
ends.sort()
placed = []
for y, label in ends:
    yy = y
    for p in placed:
        if abs(yy - p) < 0.075:
            yy = p + 0.075
    placed.append(yy)
    ax.annotate(label, (64, y), xytext=(68, yy), textcoords="data", fontsize=6.5, color=INK,
                va="center", arrowprops=None)
ax.set_xscale("log", base=2)
ax.set_xticks(N)
ax.set_xticklabels([str(n) for n in N])
ax.set_xlim(0.85, 64 * 3.6)
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Times one static image is repeated (frames)")
ax.set_ylabel("Accuracy on static letters")
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_length_shortcut.pdf")
fig.savefig(OUT / "fig_length_shortcut.png", dpi=200)

models = [("gru_base", "GRU"), ("lm_transformer", "Transformer"),
          ("resnet18_handcrop", "ResNet18, hand crop"), ("resnet18_full", "ResNet18, full frame")]
fig, ax = plt.subplots(figsize=(3.45, 2.25))
for row, (key, label) in enumerate(models):
    y = len(models) - 1 - row
    for proto, color, marker, offset in (("rnd", C[0], "o", 0.13), ("grp", C[1], "s", -0.13)):
        values = [f["matched"]["f1"] for f in ANALYSIS["cv"][key][proto]]
        ax.scatter(values, [y + offset] * len(values), s=9, color=color, alpha=0.35, linewidths=0)
        ax.scatter([np.mean(values)], [y + offset], s=34, color=color, marker=marker,
                   edgecolors="white", linewidths=0.8, zorder=3,
                   label={"rnd": "Original protocol",
                          "grp": "Signer-grouped"}[proto] if row == 0 else None)
    r = np.mean([f["matched"]["f1"] for f in ANALYSIS["cv"][key]["rnd"]])
    g = np.mean([f["matched"]["f1"] for f in ANALYSIS["cv"][key]["grp"]])
    ax.annotate(f"\u2212{r - g:.3f}", (0.982, y), fontsize=6.5, color=INK, va="center", ha="right")
ax.set_yticks(range(len(models)))
ax.set_yticklabels([label for _, label in reversed(models)])
ax.set_xlabel("Macro-F1 over 5 folds")
ax.text(0.982, len(models) - 0.45, "drop", fontsize=6.5, color=INK2, ha="right")
ax.set_xlim(0.83, 0.985)
ax.set_xticks([0.85, 0.90, 0.95])
ax.set_ylim(-0.5, len(models) - 0.2)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.2, frameon=False, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_cv.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "fig_cv.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
