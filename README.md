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
├── logs/             Slurm job logs (git-ignored)
├── report/           IEEE paper (LaTeX source, figures, report.pdf)
├── presentation/     slides (presentation.pdf)
└── docs/             project notes, idea and research memo
```

## Team

| Member | GitHub | Module |
|---|---|---|
| Jamalov, Humbat | [@Camalzadeh](https://github.com/Camalzadeh) | |
| Ibrahimova, Nezrin | [@nezrinibrahimova](https://github.com/nezrinibrahimova) | |
| Qurbanova, Sevda | [@qurbanovasevda](https://github.com/qurbanovasevda) | |
| Rzazada, Dilara | [@Dilara898](https://github.com/Dilara898) | |
| Shukurov, Elshan | [@elsensukurov145](https://github.com/elsensukurov145) | |
