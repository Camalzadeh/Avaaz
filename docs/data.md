# Data contract

Every pipeline task reads and writes the files described here. If a task needs a different format,
change this document in the same PR and tell the people whose tasks read that file.
Each task ships a test that checks its output against this contract.

Paths are relative to the repository root unless a task defines a different base. CSV files are UTF-8 with a header row.
Letters are always stored as the Azerbaijani letter (`Ç`, never a transliteration), and labels as integers from
[`src/avaaz/labels.py`](../src/avaaz/labels.py).

## Every task delivers a script and a test

| Part | Where | Rule |
|---|---|---|
| Script | `scripts/<NN>_<name>.py` | runs the whole task with one command, e.g. `python scripts/03_split.py`; paths and seed as arguments with the defaults below |
| Code | `src/avaaz/...` | functions the script calls, so other tasks can reuse them |
| Test | `tests/test_<NN>_<name>.py` | checks that the output is what this document expects |

Three kinds of test:

- **Unit tests** run on a tiny input made inside the test (a few rows, a fake image, a random array).
- **Mini-dataset tests** run the step on `tests/fixtures/mini.py`, a small synthetic dataset with the real layout
  and quirks: all 32 letters, mojibake Kaggle folders, `A1.jpg` / `ID--<n>--__<uuid>.jpg` / `D_40234.jpg` names,
  short videos in Ç/Ö/Ü folders, AzSLD sentences with digit tags, a tag without `frameRange`, a missing `Cam1`
  video and Ç tagged as `C`. Use the pytest fixtures from `tests/conftest.py`:
  - `mini_raw`: the raw files (`.kaggle`, `.zenodo`, `.sentences`);
  - `mini_pipeline`: tasks 1–3 already run on it (`.manifest`, `.near_dups`, `.splits`).
  Every new task must run end to end on the mini dataset.
- **Output checks** read the real output files. They are marked `@pytest.mark.data`, are skipped when the file
  does not exist, and only run where the real data is: `pytest -m data`.

**CI** (`.github/workflows/ci.yml`) runs `ruff check .` and `pytest -m "not data"` (unit + mini-dataset tests) on
Linux and Windows for every pull request. A pull request can be merged only when CI is green. Nobody needs the real
data or the GPU server to develop a task.

| # | Script | Output | The test checks |
|---|---|---|---|
| 1 | `01_manifest.py` | `data/processed/manifest.csv` | 10,948 + 2,544 Kaggle rows; 32 letters; ids unique; `label` matches `letter`; videos have `n_frames > 1` and `fps > 0` |
| 2 | `02_near_dups.py` | `data/processed/near_dups.csv` | every manifest id appears once; two copies of one image get the same group; two different images do not |
| 3 | `03_split.py` | `data/splits/*.csv` | every id in exactly one split; no `group_id` in two splits; ratios 70/15/15 per letter within ± 2 % or one sample, whichever is larger; same seed gives the same file |
| 4 | `04_azsld_letters.py` | `data/processed/azsld_letters.csv` | only the 55 fingerspelling sentences; letters are in `LETTERS`; `start ≤ end < framesCount`; no digits or `.`; ids unique |
| 5 | `05_data_card.py` | `docs/data_card.md`, `report/figures/data_*.png` | files exist; class counts in the card equal the counts in the split files |
| 6 | `06_landmarks.py --limit 100` | `data/landmarks/**.npz` | shapes `(T, 2, 21, 3)` and `(T, 2)`; `T = 1` for images; absent hands are all zeros; normalization puts the wrist at the origin |
| 7 | `07_landmarks_all.py` (Slurm) | all `.npz`, `landmark_report.csv` | one file per kept sample; report covers every sample; dropped samples have a reason; interpolation fills a gap between two known frames linearly |
| 8 | `08_azsld_sequences.py` | `data/splits/azsld.csv` | every clip slice is inside its recording; no sentence in two splits; letters with ≥ 10 clips have ≥ 3 test clips |
| 9 | `09` via `train.py --config configs/static_mlp.yaml` | `runs/static_mlp*/` | forward gives `(B, 32)`; the model reaches ~100 % train accuracy on 100 samples (overfit check) |
| 10 | `train.py --config configs/landmark_gru.yaml` | `runs/landmark_gru*/` | forward with padding and mask gives `(B, 32)`; padded frames do not change the output; overfit check |
| 11 | `train.py --config configs/rgb_cnn.yaml` | `runs/rgb_cnn*/` | image and video batches give `(B, 32)`; resize keeps the aspect ratio with padding; no horizontal flip; overfit check |
| 12 | `train.py --config configs/rgb_resnet18.yaml` | `runs/rgb_resnet18*/` | pretrained weights load; one step on the debug slice runs; optimizer is created once |
| 13 | `train.py` | `runs/<name>/` | a run folder has all files listed under Runs; the same seed gives the same loss on a tiny run; class weights sum as expected |
| 14 | `eval.py --run runs/<name>` | `metrics.json` | on a hand-made `preds.csv` the accuracy, macro-F1, per-class and ECE equal values computed by hand |
| 15 | `slurm/*.sh`, `.github/workflows/ci.yml`, `tests/fixtures/mini.py` | CI | CI runs `ruff` and `pytest -m "not data"` on Linux and Windows and passes; the mini dataset reproduces every known data quirk |
| 16 | `scripts/run_all.sh` | first results table | runs 1 → 14 in order and `pytest -m data` passes at the end |

## Labels

| | |
|---|---|
| Classes | 32 letters in alphabet order: `A B C Ç D E Ə F G Ğ H X I İ J K Q L M N O Ö P R S Ş T U Ü V Y Z` |
| Label id | position in `LETTERS`, 0 to 31 |
| Dynamic letters | `Ç D G K Ö Ü Y Z` (videos in the Kaggle dataset), the other 24 are static |
| Confusable pairs | `C/Ç`, `O/Ö`, `U/Ü`, `Ş/G`; each pair has one static and one dynamic letter |

Every model outputs 32 logits, including models trained only on static letters.

## Raw data

| Path | Content | Notes |
|---|---|---|
| `data/raw/AzSL Dataset/<letter>/` | Kaggle AzSL: 10,948 `.jpg` (24 static letters), 2,544 `.mp4` (8 dynamic letters) | 7 folder names are mojibake (`├ç` is `Ç`); fix with `name.encode("cp437").decode("utf-8")` |
| `data/raw/AzSLD/AzSLD_Fingerspelling.zip` | 7,359 `.jpg`: 40 per static letter, 800 frames per dynamic letter | frames of a dynamic letter come from a few videos, with no video id |
| `data/raw/AzSLD/AzSLD_Sentences.zip` | 496 sentence folders, each with `Cam1/`, `Cam2/` videos and `ann/<video>.mp4.json` | read straight from the zip, do not extract all 44 GB |

Facts about the data (checked on 2026-12-03):

- Kaggle file names are `<letter><n>.jpg|mp4`; there is **no signer id**.
- Kaggle classes have 302 to 785 samples (A, B, C are the largest).
- Kaggle images are mostly 1280×960 or 1280×720, a few 3264×2448.
- Kaggle videos have 21 to 205 frames (median 59) at 16 to 30 fps, so resample by time, not by frame count.
- AzSLD: 55 sentences contain fingerspelled words (hyphenated in `sentence_list.csv`, e.g. `S-A-H-İ-L`).
- These 55 sentences have 1,121 recordings and **3,125 letter tags**. 105 recordings have no `Cam1` video, so use `Cam2` for those.
- AzSLD letter tags are very uneven:
  - `S` 346, `D` 313, `O` 284, …, `C` 20, `Ş` 20, `K` 5, `I` 3.
  - `Ç`, `G`, `Ğ`, `Ö`, `X` have no tags at all.
  - `Ç` in `İ-Ç-Ə-R-İ-Ş-Ə-H-Ə-R` seems to be tagged as `C` (task 4 checks this).
  - Some single-character tags are digits or `.`; drop them.
- AzSLD letter clips are short: median 12 frames, 90th percentile 22, max 45.
- AzSLD has no signer id either. The recording file name is a timestamp (58 distinct dates).

## Sample ids

`sample_id` is the key that joins every table. It is ASCII-only, unique and stable:

```
kaggle-<label:02d>-<number>        kaggle-03-12                       file Ç12.mp4
azslfs-<label:02d>-<number>        azslfs-04-17                       17th file of letter D
azsld-<sentence>-<recording>       azsld-24-2022-05-31_15-58-30       one whole recording
azsld-<sentence>-<recording>-<k>   azsld-24-2022-05-31_15-58-30-03    k-th letter clip of that recording
```

The letter is encoded by the label, so ids stay ASCII. Spaces in recording names become `_`.
AzSLD Fingerspelling files are numbered 1, 2, 3 … per letter in natural filename order (`D_7` before `D_40234`). File names are not used directly: static letters are named `ID--<n>--__<uuid>.jpg`, whose trailing digits are not unique. Frame numbers of dynamic letters stay readable from `path`.

## Task outputs

### 1. Manifest: `data/processed/manifest.csv`

One row per Kaggle or AzSLD Fingerspelling file.

| Column | Type | Example |
|---|---|---|
| `sample_id` | str | `kaggle-03-12` |
| `source` | `kaggle` / `azslfs` | `kaggle` |
| `path` | str, POSIX, relative to the source dataset | `├ç/Ç12.mp4` |
| `letter` | str | `Ç` |
| `label` | int | `3` |
| `kind` | `static` / `dynamic` | `dynamic` |
| `media` | `image` / `video` | `video` |
| `width`, `height` | int | `1280`, `720` |
| `n_frames` | int, 1 for images | `59` |
| `fps` | float, empty for images | `30.0` |

For Kaggle, join `path` to the directory passed as `--kaggle`. For AzSLD Fingerspelling, open
`--zenodo` and read the ZIP member named by `path`. Both inputs can be outside the repo.

Build the manifest on the Linux server because OpenCV on Windows can fail to open videos in folders
with Azerbaijani letters. Unreadable samples are skipped and listed with their reasons in the CLI output.
OpenCV's frame count can be an estimate for some MP4 files. Task 7 handles further cleaning.

### 2. Near-duplicates: `data/processed/near_dups.csv`

| Column | Type |
|---|---|
| `sample_id` | str, every manifest row appears once |
| `group_id` | str; samples in the same group are near-duplicates, a singleton is its own group |

For AzSLD Fingerspelling dynamic letters the zip has frame numbers but no video id, and frames are sampled every ~6–9 numbers, so gaps do not show video boundaries. Each letter's frames are sorted by number and cut into 20 contiguous blocks (`--frame-blocks`); one block is one group, so neighbouring frames never land in different splits. These frames are not hashed: all frames of a letter look alike, and hashing merged the blocks into one group that cannot be split.

### 3. Splits: `data/splits/kaggle.csv`, `data/splits/azslfs.csv`, `data/splits/azsld.csv`

| Column | Type |
|---|---|
| `sample_id` | str |
| `split` | `train` / `val` / `test` |

- Kaggle and AzSLD Fingerspelling: 70 / 15 / 15 within ± 2 % or one sample per letter, stratified by letter, a whole `group_id` goes to one split, seed 42.
- AzSLD letter clips: split **by sentence** (all recordings of a sentence in one split).
  - Keep at least 3 test clips for every letter that has 10 or more clips.
- Split files are committed to git and never regenerated after 4 Dec.

### 4. AzSLD letters: `data/processed/azsld_letters.csv`

One row per letter clip.

| Column | Type | Example |
|---|---|---|
| `sample_id` | str | `azsld-24-2022-05-31_15-58-30-00` |
| `recording_id` | str, matches the landmark file of the whole recording | `azsld-24-2022-05-31_15-58-30` |
| `sentence` | int | `24` |
| `video` | str, member inside the zip | `AzSLD_Sentences/24/Cam1/2022-05-31 15-58-30.mp4` |
| `cam` | `Cam1` / `Cam2` | `Cam1` |
| `word` | str, the fingerspelled word | `SAHİL` |
| `position` | int, index of the letter in the word | `0` |
| `letter` | str, one of the 32 letters | `S` |
| `label` | int | `24` |
| `start`, `end` | int, frame range from `frameRange`, inclusive, 0-based (task 4 confirms) | `24`, `42` |

### 5. Data card: `docs/data_card.md` and `report/figures/data_*.png`

Class counts per source and split, removed samples by reason, image and video statistics, limitations
(no signer id, uneven AzSLD letters).

### 6–7. Landmarks: `data/landmarks/<source>/<sample_id>.npz`

One file per Kaggle or AzSLD Fingerspelling sample, and one per **whole AzSLD recording** (`recording_id`).
Letter clips are slices `[start : end + 1]` of the recording, so videos are never cut.

| Array | Shape, dtype | Meaning |
|---|---|---|
| `xyz` | `(T, 2, 21, 3)` float32 | MediaPipe hand landmarks; hand 0 = left, 1 = right as reported by MediaPipe on the unflipped frame; x, y in image units [0, 1], z as given |
| `present` | `(T, 2)` bool | hand detected in that frame |
| `score` | `(T, 2)` float32 | handedness confidence, 0 when absent |
| `fps` | `()` float32 | frames per second, 0 for images |

- Images have `T = 1`.
- Missing hands are stored as zeros with `present = False`.
- **Raw coordinates are stored.** Normalization (wrist-centring, scale) and resampling to a fixed length are functions in
  `src/avaaz/data/landmarks.py`, applied in the dataset, so they can be changed in experiments without re-extracting.
- Never mirror frames.

Report: `data/processed/landmark_report.csv`

| Column | Type |
|---|---|
| `sample_id` | str |
| `n_frames` | int |
| `hand_ratio` | float, share of frames with at least one hand |
| `keep` | bool |
| `reason` | str, empty when kept (`no_hand`, `too_few_frames`, …) |

Cleaning rule for videos: the hand landmarker keeps a hand only above its 0.5 detection and presence
thresholds (set explicitly in `make_landmarker`). Frames whose handedness confidence is below 0.5 also count
as missing. Every gap between two trusted frames is linearly interpolated, whatever its length.
A sample is dropped when fewer than 20 % of its frames have a hand. Images without a hand are dropped.

## Model input

A dataset item is a dict:

| Key | Landmark models | RGB models |
|---|---|---|
| `x` | `(T, 2, 21, 3)` float32, normalized | image `(3, 224, 224)` or video `(T, 3, 224, 224)`, ImageNet-normalized |
| `mask` | `(T,)` bool, True for real frames | `(T,)` bool for videos, absent for images |
| `label` | int | int |
| `sample_id` | str | str |

A model is an `nn.Module` with `forward(x, mask=None)` that returns logits `(B, 32)`.

## Runs: `runs/<run_name>/`

| File | Content |
|---|---|
| `config.yaml` | the full resolved config |
| `meta.json` | git commit, seed, start and end time, host, GPU |
| `train_log.csv` | `epoch, train_loss, train_acc, val_loss, val_acc, val_macro_f1, lr` (`train_acc` is measured on the augmented training batches in train mode) |
| `preds.csv` | `sample_id, split, label, pred, prob_00 … prob_31` for val (and test once, on 15 Dec) |
| `metrics.json` | `accuracy, macro_f1, classes_evaluated, top5_accuracy, by_kind, per_class{letter: {f1, support}}, pairs{…}, ece` per evaluated split |

Run `python eval.py --run runs/<name>` to recompute metrics from the saved `preds.csv`.
Macro-F1 averages only classes with ground-truth examples. A class with examples and no correct
predictions has F1 of zero. This rule also applies to validation checkpoint selection.
Top-5 accuracy measures whether the true letter is among the five highest probabilities,
breaking ties by class ID. Static and dynamic metrics use the true letter to select rows and
report their accuracy, macro-F1 and support. Groups without examples report null scores.
The confusion matrix uses true labels as rows and predictions as columns. ECE uses 15
equal-width confidence bins.
The report includes separate source metrics when sample IDs have a `kaggle`, `azslfs` or
`azsld` prefix. The evaluator reads the predictions already present and preserves their
split's training loss, seed and best epoch when those fields exist.

Checkpoints go to `checkpoints/<run_name>/` (git-ignored, server only).
Configs live in `configs/<name>.yaml` with sections `data`, `model`, `train` and a top-level `seed`.
Final results use seeds 0, 1, 2 and report mean ± std.

## Test sets

Kaggle test, AzSLD Fingerspelling test and AzSLD letters test are evaluated **once, on 15 Dec**.
Until then only `train` and `val` are used for any decision.

### MediaPipe model and landmark extraction

Download the [MediaPipe Hand Landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)
to `data/raw/hand_landmarker.task`. Both landmark scripts accept a custom path via `--model`.

For full extraction, `scripts/07_landmarks_all.py --skip-existing` reuses valid
landmark archives. Parallel workers use zero-based `--shard i/N` and write
`landmark_report.shard-i-of-N.csv`. Run `--merge-reports N` with the same inputs
to reconstruct the canonical `landmark_report.csv` in manifest order.

### AzSLD signers

AzSLD is a single dataset, but its components were recorded by different groups of people (Alishzade & Hasanov, *Data in Brief* 58, 111230, 2025). The paper reports 43 signers in total. AzSLD Sentences was recorded by native Deaf signers: each sentence was signed by at least 18 of the 40 participants (the Zenodo record says 18 to 25 signers per sentence), in a lab with a white background and two cameras. The isolated fingerspelling samples in the paper come from more than 200 non-native volunteers collected through a Telegram bot and validated by native signers, so the two parts were most likely recorded by different people. We cannot verify this: neither our files nor the annotation JSONs contain a signer ID, and the Zenodo fingerspelling archive we use (7,359 frames) does not match the paper's count (10,864 images and 3,587 videos).

Consequences: the "native test" may not be completely signer-independent from AzSLD Fingerspelling, and because every sentence is recorded by many of the same signers, our sentence-level split shares signers between the AzSLD train and test parts.

## Browser model export

Run `python scripts/26_export_onnx.py --run runs/<landmark_run>` with a finished
32-class LandmarkGRU run. The script uses the run's `config.yaml` and loads
`checkpoints/<landmark_run>/best.pt`. It writes `demo/model.onnx` and
`demo/fixture.json`. Use `--checkpoints-dir` or `--output-dir` to override the
respective directories.

The ONNX inputs are normalized float32 landmarks `x` with shape `(1, T, 2, 21, 3)`
and a boolean frame mask `mask` with shape `(1, T)`. Supply at least one valid frame.
The frame count `T` may vary. The output `probabilities` has shape `(1, 32)` and follows
the repository's alphabet order. The fixture contains the same named tensors
as nested arrays and a `letters` array for the class order.

## Kaggle-only RGB and inference efficiency

Train the Kaggle-only ResNet18 with
`python -m avaaz.train --config configs/rgb_resnet18_kaggle.yaml --run-name rgb_resnet18_kaggle_s0`.
Use the matching seed and run-name suffix for each repeat so the results aggregator
groups Kaggle-only runs separately from the mixed-source baseline.

After training, run `python scripts/22_benchmark.py --runs runs/<run_a> runs/<run_b>`
to write `report/tables/efficiency.csv`. Each row records the model's parameter
count, its `best.pt` size in decimal MB, and the median CPU forward-pass time
in milliseconds. Measurements use batch size one, one CPU thread, 20 warm-up
passes and 100 timed passes. The table records each synthetic input shape.
LandmarkGRU uses 32 frames, the static MLP uses one frame, and RGB models use
one image at their configured resolution. Timing covers model inference.
