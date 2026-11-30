# Avaaz

**Azerbaijani Sign Language (AzSL) recognition with deep learning.**

Avaaz is the capstone project for the Deep Learning course (DLE-AI-202) at AI Academy.
The goal is to train models that recognise the AzSL fingerspelling alphabet from images and short videos.

## Dataset

Primary dataset: [AzSL Dataset](https://www.kaggle.com/datasets/aykhannazimzada/azsl-dataset) (Kaggle, Aykhan Nazimzada, 2022)

| | |
|---|---|
| Classes | 32 letters of the AzSL alphabet |
| Static letters | 24, one frame each, ~11,000 images |
| Dynamic letters | 8, hand motion, ~2,500 videos |
| Size | ~3.4 GB |

### Download

The data is not stored in this repository. Using the [Kaggle API](https://github.com/Kaggle/kaggle-api):

```bash
pip install kaggle
kaggle datasets download -d aykhannazimzada/azsl-dataset -p data/raw --unzip
```

## Repository structure

```
Avaaz/
├── src/              source code (data, models, training, evaluation)
├── scripts/          entry points and helper scripts
├── notebooks/        exploration and prototyping
├── tests/            unit tests
├── data/
│   ├── raw/          downloaded dataset (git-ignored)
│   └── processed/    preprocessed data (git-ignored)
├── runs/             tracked experiment runs (configs, metrics, logs)
├── report/           IEEE paper (LaTeX source, figures, report.pdf)
├── presentation/     slides (presentation.pdf)
└── docs/             project notes, idea and research memo
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Team

| Member | Module |
|---|---|
| Jamalov, Humbat | |
