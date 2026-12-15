#!/bin/bash
#SBATCH --job-name=avaaz-data
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

step() {
    echo "== $1 ($(date -Is))"
}

step "1 manifest"
python scripts/01_manifest.py
step "2 near-duplicates"
python scripts/02_near_duplicates.py
step "3 splits"
if [[ -f data/splits/kaggle.csv && -f data/splits/azslfs.csv ]]; then
    echo "committed split files found, keeping them"
else
    python scripts/03_split.py
fi
step "4 AzSLD letters"
python scripts/04_azsld_letters.py
step "5 data card"
python scripts/05_data_card.py
step "6 landmark sample"
python scripts/06_landmarks.py --limit 100
step "7 all landmarks"
bash slurm/landmarks.sh
step "8 AzSLD clip split"
python scripts/08_azsld_sequences.py
step "output checks"
python -m pytest -m data -q
echo "data pipeline finished at $(date -Is)"
