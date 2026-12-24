# Estimated signer groups and signer-grouped cross-validation (version 2)

Neither dataset has signer ids (see [docs/data.md](../../docs/data.md)), so the original Kaggle split keeps
near-duplicate images together but cannot keep a *person* together. This folder estimates signer groups from
the data and repeats the main comparison with 5-fold cross-validation grouped by those estimated signers.
It is Section VIII of the version 2 report. **The test split is never loaded**; every number here comes from
the 11,468 train and validation samples.

Results: [RESULTS.md](RESULTS.md).

## What is published and what is not

| Published here | Kept local |
|---|---|
| all code of the pipeline | `signer_ids.csv` (the per-sample signer ids and groups) |
| per-run configs, metrics, train curves (`runs/*/`) | the fold split files and per-sample predictions (`preds.csv`) |
| aggregate analysis (`analysis/analysis.json`) | face crops, face embeddings and contact sheets |

The signer ids would let anyone link the photos and videos of one person across the dataset, so they stay
local, together with everything that reveals them (fold splits, per-sample predictions). The ids serve only to
build evaluation splits. The scripts that only render images of people for the visual checks are not included.

## Method (short)

1. **Embeddings.** For every sample, DINOv2 ViT-S/14 embeddings of three views: the scene with the hand box
   filled by its mean color, the full frame and the hand crop (videos: mean over three frames).
   Rare JPEG quantization tables are kept as a device signature.
2. **Clustering.** Weighted concatenation (scene 1, full 0.5, hand 0.5, device 0.15), average-linkage
   agglomerative clustering on cosine distance.
3. **Must-links** by union-find: near-duplicate groups; 31 "pure" video sessions (one device, minutes apart,
   the 8 dynamic letters without repetition, each checked visually); faces (MTCNN detection, FaceNet/VGGFace2
   embeddings, cosine similarity ≥ 0.72 among the 249 clear faces).
4. **Two levels.** Fine threshold 0.3 → 3,136 *signer ids* ("one person in one setting", median size 2).
   Coarse threshold 0.4 merged with the fine components → 1,308 *signer groups* (largest 5.8 %). Splits use
   the groups.
5. **Quality.** 85 % / 93 % of same-session pairs land in the same fine / coarse cluster before any must-link.
   Visual audit of 100 random ids (each sample next to up to five members, 434 member images): one author found 91 ids
   pure, and 416 of 434 sample–member pairs (96 %) show the same person; a separate AI pass agreed on 90 of 100.
   Held-out face pairs: only 23 % share a signer id and 52 % a signer group, so one person often spans several
   groups. **The grouped drops are lower bounds** for a truly signer-independent split.
6. **CV.** Train+val pooled, `StratifiedGroupKFold` (shuffled, seed 0), 5 folds. `rnd` = grouped by
   near-duplicate group only (the original protocol, ~85 % of a fold's val samples share a signer id with its
   train folds); `grp` = grouped by signer group (none do). Four models with their version 1 / version 2
   configs, one seed per fold, 40 runs on Kaggle T4 GPUs.

## Files

| Path | What it does |
|---|---|
| `signer/meta.py RAW MANIFEST LANDMARKS OUT`, `signer/qt.py RAW MANIFEST OUT_JSON` | EXIF / MP4 metadata (size, device, creation time) and JPEG quantization-table signatures |
| `signer/embed.py RAW MANIFEST LANDMARKS OUT` | DINOv2 embeddings of the three views → `OUT/dino.npz` |
| `signer/extract.py RAW MANIFEST OUT_FACE` | MTCNN faces + FaceNet embeddings → `OUT_FACE/features.npz`, `meta.jsonl` |
| `signer/cluster.py OUT AVAAZ` | one clustering run and its quality metrics (`THRESH`, `W_*`, `SAVE` env vars) |
| `signer/grid2.py OUT AVAAZ` | grid over weights (`CONFIGS`) and thresholds (`THRESHS`) |
| `signer/faces.py OUT AVAAZ` | face similarity against the fine clusters (needs `SAVE=c03.csv THRESH=0.3 cluster.py` first) |
| `signer/final.py OUT AVAAZ` | must-links + two levels → `OUT/signer_ids.csv`; run with `COARSE=0.4 FACE_SIM=0.72` |
| `signer/leak.py`, `signer/boot.py` | seen vs unseen signers on the original val split; signer-level bootstrap |
| `cv/make_cv_splits.py AVAAZ SIGNER_IDS OUT` | the 10 fold files `rnd0-4.csv`, `grp0-4.csv` + `report.json` |
| `cv/exp.py` | `experiments/post_defense/exp.py` plus `SPLIT_FILE` / `RUN_PREFIX` and the full-frame ResNet18 |
| `cv/make_cv_kernels.py`, `cv/runner_template.py` | build the three Kaggle scripts (`avaaz-cv-a/b/c`); expects the fold files in `cv/cv/` |
| `cv/summarize_cv.py RUNS... OUT` | the all-samples CV table (motion-pair column needs `preds.csv`) |
| `analysis/analyze.py CV_RUNS OUT PRED_ROOT` | matched-sample metrics → `analysis.json` (`PRED_ROOT/*/runs/<run>/preds.csv`: post-defense predictions) |
| `analysis/tables.py analysis.json` | the matched tables of RESULTS.md |
| `analysis/boot_matched.py` | seen/unseen bootstrap restricted to the samples with landmarks |
| `analysis/bench.py AVAAZ_SRC` | parameters and CPU latency of the GRU, big GRU and Transformer |
| `analysis/figures.py ../post_defense/RESULTS.md analysis.json OUT_DIR` | the two new figures of the version 2 report (length shortcut, CV) |
| `runs/cv_{rnd,grp}{0-4}_{model}_s0/` | config, metrics, train/val accuracy, train log of each run (no checkpoints, no predictions) |

`RAW` is the unzipped Kaggle dataset, `MANIFEST` is `data/processed/manifest.csv`, `LANDMARKS` is
`data/landmarks/kaggle`, `AVAAZ` is the repository root. All scripts were run with `python -I` on a laptop
(embeddings ~80 min, faces ~20 min on CPU), the CV on Kaggle.

## Why "matched samples"

The image models score all 2,024 validation samples, the landmark models only the 1,896 with usable landmarks.
The 128 samples without landmarks are harder, so comparing the two groups on their own sample sets understates the
image models by about 0.02 macro-F1. Every comparison in the report and in RESULTS.md is therefore made on the
samples that all compared models scored.
