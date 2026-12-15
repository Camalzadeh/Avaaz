#!/bin/bash
#SBATCH --job-name=avaaz-analysis
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

split=${1:-val}
if [[ "$split" != val && "$split" != test ]]; then
    echo "usage: sbatch slurm/analysis.sh [val|test]" >&2
    exit 2
fi
mapfile -t runs < <(bash slurm/final_runs.sh)
if ((${#runs[@]} == 0)); then
    echo "no runs under runs/ match a config in configs/" >&2
    exit 1
fi

tables="report/tables/$split"
figures="report/figures/$split"
final=$(mktemp -d)
cross=$(mktemp -d)
trap 'rm -rf "$final" "$cross"' EXIT
mkdir -p "$tables/cross_domain" "$figures"
failed=0

for run in "${runs[@]}"; do
    name=$(basename "$run")
    python eval.py --run "$run" || failed=1
    ln -s "$PWD/$run" "$final/$name"
    if [[ "$name" == landmark_gru* ]]; then
        if python scripts/25_cross_domain.py --run "$run" --split "$split" && python eval.py --run "${run}_on_azsld"; then
            ln -s "$PWD/${run}_on_azsld" "$cross/${name%_s*}_on_azsld_s${name##*_s}"
        else
            failed=1
        fi
    fi
done

python scripts/24_aggregate.py --runs-dir "$final" --output-dir "$tables" --split "$split" || failed=1
python scripts/24_aggregate.py --runs-dir "$cross" --output-dir "$tables/cross_domain" --split "$split" || failed=1

confusion=()
for run in runs/landmark_gru_s[0-9] runs/landmark_gru_big_s[0-9] runs/rgb_resnet18_s[0-9]; do
    if [[ -f "$run/preds.csv" ]]; then
        confusion+=("$run")
    fi
done
if ((${#confusion[@]})); then
    python scripts/23_confusion_analysis.py --split "$split" --runs "${confusion[@]}" \
        --figures-dir "$figures" --tables-dir "$tables" || failed=1
fi
python scripts/29_ensemble.py --split "$split" --output "$tables/ensemble.csv" || failed=1

echo "analysis of the $split split finished at $(date -Is), failed=$failed"
exit "$failed"
