# Data contract

Every pipeline task reads and writes the files described here. If a task needs a different format,
change this document in the same PR and tell the people whose tasks read that file.
Each task ships a test that checks its output against this contract.

All paths are relative to the repository root. CSV files are UTF-8 with a header row.
Letters are always stored as the Azerbaijani letter (`Ç`, never a transliteration), and labels as integers from
[`src/avaaz/labels.py`](../src/avaaz/labels.py).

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
azslfs-<label:02d>-<number>        azslfs-24-7                        7th file of letter S
azsld-<sentence>-<recording>       azsld-24-2022-05-31_15-58-30       one whole recording
azsld-<sentence>-<recording>-<k>   azsld-24-2022-05-31_15-58-30-03    k-th letter clip of that recording
```

The letter is encoded by the label, so ids stay ASCII. Spaces in recording names become `_`.
How AzSLD Fingerspelling files are numbered is decided in task 1 and written back here.

## Task outputs

### 1. Manifest: `data/processed/manifest.csv`

One row per Kaggle or AzSLD Fingerspelling file.

| Column | Type | Example |
|---|---|---|
| `sample_id` | str | `kaggle-03-12` |
| `source` | `kaggle` / `azslfs` | `kaggle` |
| `path` | str, POSIX, relative to repo root | `data/raw/AzSL Dataset/├ç/Ç12.mp4` |
| `letter` | str | `Ç` |
| `label` | int | `3` |
| `kind` | `static` / `dynamic` | `dynamic` |
| `media` | `image` / `video` | `video` |
| `width`, `height` | int | `1280`, `720` |
| `n_frames` | int, 1 for images | `59` |
| `fps` | float, empty for images | `30.0` |

AzSLD Fingerspelling files are read from inside the zip; `path` is then `<zip path>::<member>`.

### 2. Near-duplicates: `data/processed/near_dups.csv`

| Column | Type |
|---|---|
| `sample_id` | str, every manifest row appears once |
| `group_id` | str; samples in the same group are near-duplicates, a singleton is its own group |

For AzSLD Fingerspelling dynamic frames, consecutive frames of one video must land in one group.

### 3. Splits: `data/splits/kaggle.csv`, `data/splits/azslfs.csv`, `data/splits/azsld.csv`

| Column | Type |
|---|---|
| `sample_id` | str |
| `split` | `train` / `val` / `test` |

- Kaggle and AzSLD Fingerspelling: 70 / 15 / 15, stratified by letter, a whole `group_id` goes to one split, seed 42.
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

Cleaning rule for videos: frames with confidence < 0.5 count as missing and are linearly interpolated.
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
| `train_log.csv` | `epoch, train_loss, val_loss, val_acc, val_macro_f1, lr` |
| `preds.csv` | `sample_id, split, label, pred, prob_00 … prob_31` for val (and test once, on 15 Dec) |
| `metrics.json` | `accuracy, macro_f1, per_class{letter: {f1, support}}, pairs{…}, ece` per evaluated split |

Checkpoints go to `checkpoints/<run_name>/` (git-ignored, server only).
Configs live in `configs/<name>.yaml` with sections `data`, `model`, `train` and a top-level `seed`.
Final results use seeds 0, 1, 2 and report mean ± std.

## Test sets

Kaggle test, AzSLD Fingerspelling test and AzSLD letters test are evaluated **once, on 15 Dec**.
Until then only `train` and `val` are used for any decision.
