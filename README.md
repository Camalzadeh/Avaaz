# Avaaz

**Azerbaijani Sign Language (AzSL) recognition with deep learning.**

Avaaz is the capstone project for the Deep Learning course (DLE-AI-202) at AI Academy.
We train models that recognise the AzSL fingerspelling alphabet and study how well models trained on
isolated letters transfer to fluent fingerspelling by native signers. See [docs/plan.md](docs/plan.md).

## Datasets

### Training: AzSL Dataset

[AzSL Dataset](https://www.kaggle.com/datasets/aykhannazimzada/azsl-dataset) (Kaggle, Aykhan Nazimzada, 2022)

| | |
|---|---|
| Classes | 32 letters of the AzSL alphabet |
| Static letters | 24, one frame each, ~11,000 images |
| Dynamic letters | 8, hand motion, ~2,500 videos |
| Size | ~3.4 GB |

### Download

The data is not stored in this repository. It is downloaded with the
[Kaggle API](https://github.com/Kaggle/kaggle-api), which needs a Kaggle API token
(`~/.kaggle/kaggle.json` or the `KAGGLE_API_TOKEN` environment variable):

```bash
kaggle datasets download -d aykhannazimzada/azsl-dataset -p data/raw --unzip
```

### Out-of-domain test: AzSLD Sentences

[AzSLD](https://doi.org/10.5281/zenodo.14222948) (Alishzade & Hasanov, CC BY 4.0). We use only the 55 sentences
that contain fingerspelled words; every letter is annotated with its frame range, so letter clips can be cut
from fluent signing by native signers.

> N. Alishzade and J. Hasanov, "AzSLD: Azerbaijani sign language dataset for fingerspelling, word, and sentence
> translation with baseline software," *Data in Brief*, vol. 58, 111230, 2025, doi: 10.1016/j.dib.2024.111230.

Download `AzSLD_Fingerspelling.zip` and `AzSLD_Sentences.zip` from the Zenodo record into `data/raw/AzSLD/`.
Landmark extraction also needs the MediaPipe
[Hand Landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)
at `data/raw/hand_landmarker.task`. See [docs/data.md](docs/data.md) for the full data contract.

## Setup

Python 3.11 or newer. PyTorch is installed from the CUDA 12.8 index, which matches the course GPU server.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-torch.txt
pip install -r requirements.txt
```

On the course GPU server the team virtual environment is already active in the JupyterLab terminal,
so only the two `pip install` commands are needed (once per team).

## Running on the GPU server

GPU work runs only as Slurm jobs, never inside the notebook. Submit from the repository root:

```bash
sbatch slurm/debug.sh <script.py> [args]
sbatch slurm/run.sh <script.py> [args]
squeue --me
tail -f logs/<job-name>-<job-id>.out
```

| Script | Slice | Time limit | Use |
|---|---|---|---|
| `slurm/debug.sh` | `1g.20gb` (debug) | 20 min | smoke tests, environment checks |
| `slurm/run.sh` | `2g.20gb` (fast) | 4 h, max 8 h | training and evaluation |

See [docs/server.md](docs/server.md) for the team workflow, limits and etiquette.

## Reproducing the results

All commands run from the repository root on the GPU server.

1. **Data pipeline** (tasks 1-8, about 8 h of CPU time for landmark extraction). It keeps the committed split
   files and ends with `pytest -m data`:

   ```bash
   sbatch scripts/run_all.sh
   ```

2. **Headline model**, three seeds, then the results table (`report/tables/results.csv` and `results.tex`):

   ```bash
   bash slurm/seeds.sh configs/landmark_gru_big.yaml
   python scripts/24_aggregate.py
   ```

   Any other config works the same way, for example `configs/landmark_gru.yaml` or `configs/rgb_resnet18.yaml`.
   Runs are written to `runs/<config>_s<seed>/` (config, metrics; predictions are git-ignored).

3. **Analysis** of all finished runs: evaluation, AzSLD cross-domain evaluation of every landmark GRU, results
   tables, confusion matrices and the GRU + ResNet18 ensemble (`report/tables/val/`, `report/figures/val/`):

   ```bash
   sbatch slurm/analysis.sh val
   python scripts/22_benchmark.py --runs runs/landmark_gru_s0 runs/rgb_resnet18_s0
   python scripts/26_export_onnx.py --run runs/landmark_gru_big_s1
   ```

4. **Test split, once.** `slurm/test_once.sh` refuses to start while jobs are queued, a run is unfinished or any
   run already has test predictions. It then predicts the test split for every run and repeats the analysis on it
   (`report/tables/test/`). The job, commit and runs are recorded in `runs/TEST_RUN.txt`:

   ```bash
   bash slurm/test_once.sh
   ```

5. **Report figures** from the tracked metrics (no model is run): the confusable-pair errors on the test split
   and the AzSLD curve on validation (`report/figures/fig_pairs.pdf`, `report/figures/fig_azsld_curve.pdf`):

   ```bash
   python scripts/30_paper_figures.py
   ```

## Results

Mean ± standard deviation over seeds 0, 1 and 2. Full tables: `report/tables/val/` and `report/tables/test/`;
the paper is `report/report.pdf`.

### Validation

| Model | Input | Classes | Macro-F1 | Accuracy | ECE |
|---|---|---|---|---|---|
| Small CNN (baseline, from scratch) | RGB | 32 | 0.162 ± 0.060 | 0.221 ± 0.064 | 0.075 |
| ResNet18 (ImageNet, fine-tuned) | RGB | 32 | 0.929 ± 0.007 | 0.930 ± 0.007 | 0.109 |
| Static MLP | landmarks | 24 static | 0.953 ± 0.004 | 0.955 ± 0.004 | 0.088 |
| GRU 1×128 | landmark sequence | 32 | 0.929 ± 0.002 | 0.931 ± 0.002 | 0.148 |
| GRU 1×128, no augmentation | landmark sequence | 32 | 0.927 ± 0.003 | 0.929 ± 0.003 | 0.148 |
| GRU 1×128, no label smoothing | landmark sequence | 32 | 0.934 ± 0.002 | 0.936 ± 0.002 | 0.020 |
| **GRU 2×256** | landmark sequence | 32 | **0.942 ± 0.005** | **0.944 ± 0.005** | 0.108 |
| GRU 2×256, no label smoothing | landmark sequence | 32 | 0.938 ± 0.001 | 0.940 ± 0.001 | 0.013 |

- ResNet18 is validated on Kaggle and AzSLD Fingerspelling frames (3,128 samples); the landmark models on Kaggle
  only (1,896 samples). On the same 1,896 Kaggle samples ResNet18 reaches a macro-F1 of 0.898 ± 0.013, the
  Kaggle-only ResNet18 (`configs/rgb_resnet18_kaggle.yaml`) 0.903 ± 0.008.
- Late fusion (averaged probabilities) of the GRU 2×256 and the Kaggle-only ResNet18 reaches 0.961 ± 0.003
  (`report/tables/val/ensemble.csv`).
- The GRU makes no errors on the confusable pairs C/Ç, O/Ö, U/Ü and Ş/G, which share a hand shape and differ only
  in motion; ResNet18 confuses Ö with O and Ç with C (see `scripts/23_confusion_analysis.py`).
- Cross-domain, on AzSLD letter clips cut from native signers' sentences (validation, 8 letters present), the
  Kaggle-trained GRU reaches a macro-F1 of 0.108 ± 0.022. Adding 10 % of the AzSLD training recordings
  (`configs/landmark_gru_azsld10.yaml`) raises it to 0.547 ± 0.025 while Kaggle validation stays at 0.923;
  25, 50 and 100 % give 0.735 ± 0.007, 0.763 ± 0.015 and 0.794 ± 0.006 (Kaggle 0.922–0.926). The 25–100 % runs
  were trained after the test run and have validation results only.

### Test (run once)

`slurm/test_once.sh`, job 192, 15 Dec 2026, commit `f41bc73`, 30 runs (`runs/TEST_RUN.txt`). Kaggle test,
1,918 of 2,024 samples with usable landmarks; RGB models on the same samples.

| Model | Macro-F1 | Accuracy | ECE |
|---|---|---|---|
| ResNet18, Kaggle only | 0.894 ± 0.004 | 0.904 ± 0.004 | – |
| ResNet18, Kaggle + AzSLD frames | 0.888 ± 0.004 | 0.899 ± 0.004 | – |
| GRU 1×128 | 0.923 ± 0.007 | 0.925 ± 0.007 | 0.150 |
| GRU 1×128, no augmentation | 0.924 ± 0.005 | 0.927 ± 0.005 | 0.154 |
| GRU 1×128, no label smoothing | 0.929 ± 0.008 | 0.932 ± 0.008 | 0.026 |
| **GRU 2×256** | **0.939 ± 0.009** | **0.941 ± 0.008** | 0.111 |
| GRU 2×256, no label smoothing | 0.930 ± 0.006 | 0.932 ± 0.005 | 0.013 |
| GRU 1×128 + ResNet18 (fusion) | 0.956 ± 0.003 | 0.958 ± 0.003 | – |
| **GRU 2×256 + ResNet18 (fusion)** | **0.959 ± 0.003** | **0.961 ± 0.003** | – |
| Static MLP (24 static letters) | 0.943 ± 0.003 | 0.945 ± 0.002 | 0.082 |
| Small CNN (all 3,128 test samples) | 0.164 ± 0.053 | 0.230 ± 0.056 | 0.083 |

- On the confusable pairs the GRU models again make no error; ResNet18 labels Ç as C 16–21, Ö as O 10–23 and
  Ü as U 7–12 times per seed (`report/tables/test/confusable_pairs.csv`).
- AzSLD test clips (1,204 clips, 26 letters): Kaggle-trained GRU 0.106 ± 0.024, GRU with 10 % AzSLD
  0.245 ± 0.019 (`report/tables/test/cross_domain/`).

### After the defense (validation only, version 2)

The test split was not used again. Details: [experiments/post_defense/](experiments/post_defense/README.md) and
[experiments/signer_cv/](experiments/signer_cv/README.md).

- A ResNet18 on a MediaPipe hand crop reaches 0.952 ± 0.002 macro-F1 on the 1,896 landmark samples, level with a
  small landmark Transformer (0.951 ± 0.003, 81k parameters); much of the old pixel-vs-skeleton gap was the hand
  location. The landmark models still make no errors inside the motion pairs, the hand-crop ResNet18 7–11 per seed.
- The GRU uses sequence length as a shortcut (a static image repeated 64 times is read as a dynamic letter).
  Mixing single and repeated static frames in training removes it.
- Signer groups were estimated from the data (scene and face embeddings, must-links). In 5-fold CV grouped by
  these groups, every model loses at most about two points against the original grouping (Transformer 0.004,
  hand-crop ResNet18 0.011, full-frame ResNet18 0.021); the groups are incomplete, so these are lower bounds.
- The web demo now runs the Transformer with temperature 0.75 (ECE 0.065 → 0.013).

### Efficiency

`scripts/22_benchmark.py`, single-thread CPU on the server, batch one (landmarks: 32 frames, RGB: 224×224).

| Model | Parameters | Size | Latency |
|---|---|---|---|
| Static MLP | 69.5k | 0.28 MB | 0.05 ms |
| GRU 1×128 | 102k | 0.41 MB | 0.85 ms |
| GRU 2×256 | 698k | 2.79 MB | 2.71 ms |
| Small CNN | 36.1k | 0.15 MB | 1.40 ms |
| ResNet18 | 11.2M | 44.9 MB | 49.0 ms |

## Repository structure

```
Avaaz/
├── src/avaaz/        Python package (data, models, training, evaluation)
├── scripts/          entry points and helper scripts
├── slurm/            Slurm job scripts for the GPU server
├── notebooks/        exploration and prototyping
├── tests/            unit tests
├── data/
│   ├── raw/          downloaded dataset (git-ignored)
│   └── processed/    preprocessed data (git-ignored)
├── runs/             tracked experiment runs (configs, metrics)
├── experiments/      post-defense experiments and signer-grouped CV (validation only)
├── logs/             Slurm job logs (git-ignored)
├── report/           IEEE paper (LaTeX source, figures, report.pdf)
├── presentation/     slides (presentation.pdf)
└── docs/             project notes, idea and research memo
```

## Team

| Member | GitHub | Module |
|---|---|---|
| Jamalov, Humbat | [@Camalzadeh](https://github.com/Camalzadeh) | data contract and labels, data card, CI, server runs, integration |
| Ibrahimova, Nezrin | [@nezrinibrahimova](https://github.com/nezrinibrahimova) | splits, static MLP, small CNN, training loop, test prediction, results aggregation |
| Qurbanova, Sevda | [@qurbanovasevda](https://github.com/qurbanovasevda) | near-duplicates, landmark extraction, landmark GRU, confusion analysis |
| Rzazada, Dilara | [@Dilara898](https://github.com/Dilara898) | AzSLD annotations and clips, domain shift, AzSLD curve, browser demo |
| Shukurov, Elshan | [@elsensukurov](https://github.com/elsensukurov) | manifest, ResNet18 fine-tuning, evaluation metrics, ONNX export, benchmark |
