#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 || ! -f "$1" ]]; then
    echo "usage: bash slurm/seeds.sh configs/<name>.yaml [seed ...]" >&2
    exit 2
fi

config=$1
shift
seeds=("$@")
if ((${#seeds[@]} == 0)); then
    seeds=(0 1 2)
fi
name=$(basename "$config" .yaml)
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p logs

for seed in "${seeds[@]}"; do
    run="${name}_s${seed}"
    if [[ -e "runs/$run" ]]; then
        echo "runs/$run already exists, skipping"
        continue
    fi
    id=$(sbatch --parsable --job-name="$run" slurm/run.sh -m avaaz.train --config "$config" --seed "$seed" --run-name "$run")
    echo "submitted job $id for runs/$run"
done
echo "when the jobs finish: python scripts/24_aggregate.py"
