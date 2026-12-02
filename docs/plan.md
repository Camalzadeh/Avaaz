# Avaaz — project plan (1–20 Dec 2026)

## Research question

How well does a model trained on **isolated, crowd-sourced AzSL letters** recognise letters in **fluent fingerspelling by native signers**, and how does a lightweight **hand-landmark** model compare with an **RGB CNN** in accuracy, latency and model size?

| Contribution | How |
|---|---|
| C1. Domain-shift evaluation (main) | train on the Kaggle AzSL dataset, test on letter clips cut from AzSLD sentences (native signers); also word-level CER / word accuracy |
| C2. Landmark vs RGB vs fusion | same splits, 3 seeds; accuracy, macro-F1, latency, model size |
| C3. Confusable letters | Ç/C, O/Ö, U/Ü, Ş/G share a handshape and differ only in motion; per-pair analysis |
| C4. Rigorous protocol | video-level splits, near-duplicate check, test set used once, one-command reproduction |
| Demo | browser app (PWA): MediaPipe + ONNX model running on the phone |

Team ideas (losses, augmentation, multi-task heads, architectures) plug into the same pipeline as new configs.

## Data

| Dataset | Role | Size | License |
|---|---|---|---|
| [AzSL Dataset (Kaggle)](https://www.kaggle.com/datasets/aykhannazimzada/azsl-dataset) | train / val / test (in-domain) | ~11k images + ~2.5k videos | unknown, being clarified |
| [AzSLD Sentences](https://doi.org/10.5281/zenodo.14222948), 55 sentences with fingerspelled words | out-of-domain test | ~1.2k recordings, ~6.8k letter clips | CC BY 4.0 |

## Pipeline

| # | Stage | Output | Runs on |
|---|---|---|---|
| 1 | Download (Kaggle + the 55 AzSLD sentence folders only) | `data/raw/` | CPU job |
| 2 | Splits (video level, near-duplicate check) | `data/splits/*.csv` (committed) | CPU |
| 3 | MediaPipe hand landmarks, extracted once | `data/landmarks/*.npy` | CPU job |
| 4 | Cut AzSLD letter clips using annotation `frameRange` | out-of-domain test set | CPU job |
| 5 | Train: one config = one run | `runs/<name>/` (config, seed, commit, metrics) | landmark: CPU, RGB: GPU |
| 6 | Evaluate | tables, confusion matrices, pair and domain-shift analysis | CPU |
| 7 | Export ONNX, measure latency | demo model | CPU |

## Where things run

```
laptop          code -> git push (branch -> PR -> main)
GPU server      git pull -> sbatch slurm/run.sh <script> -> logs/, runs/
GitHub Actions  CI: lint + tests on CPU, no credentials
GitHub Pages    PWA demo, model runs in the browser
```

Server access files (VPN config, token) never go to GitHub, including Actions secrets.

## Modules

| # | Module | Scope |
|---|---|---|
| A | Data | download, splits, near-duplicates, landmarks, AzSLD letter clips, data card |
| B | RGB models | small CNN baseline, ResNet18 / MobileNetV2 fine-tuning, fusion |
| C | Landmark models and ideas | MLP, GRU / 1D-conv, loss and augmentation experiments |
| D | Experiments and evaluation | Slurm, seeds, run tracking, evaluation script, latency, CI |
| E | Demo and writing | ONNX export, PWA, paper editing, slides |

Owners are listed in the README.

## Timeline

| Phase | Dates | Goal |
|---|---|---|
| 0. Start | 1–3 Dec | server access, data on server, EDA, splits fixed, owners assigned |
| 1. Pipeline + baselines | 4–7 Dec | landmarks, AzSLD clips, landmark MLP + small CNN, evaluation script, CI |
| 2. Main models | 8–11 Dec | RGB fine-tuning, dynamic-letter model, first domain-shift result, demo skeleton |
| Check-in | 12 Dec | questions, splits, baselines, first results, demo |
| 3. Ideas + ablations | 12–15 Dec | team ideas, RGB vs landmark vs fusion, 3 seeds, latency |
| 4. Final | 15–17 Dec | test once, error analysis, paper, slides, contribution report, tag `v1.0-final` |
| Code freeze | 18 Dec, 23:59 | |
| Defense | 20 Dec | |

## Rules

- `main` is protected: no direct pushes, for anyone. Branch `<name>/<NN>-<short-description>`, open a PR, get **1 approval** from another member and resolve all comments; the author merges. New commits after approval dismiss the approvals.
- One fast-slice GPU job at a time for the team; announce it in the team chat first. Long runs must resume from checkpoints.
- Tune on validation only. The test sets are evaluated once, on 15 Dec.
- Everyone commits from their own account.
