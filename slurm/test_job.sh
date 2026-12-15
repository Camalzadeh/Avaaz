#!/bin/bash
#SBATCH --job-name=avaaz-test
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "test run of commit $(git rev-parse --short HEAD) at $(date -Is)"
mapfile -t runs < <(bash slurm/final_runs.sh)
failed=0
for run in "${runs[@]}"; do
    echo "== $run"
    python scripts/21_predict_test.py --run "$run" || failed=1
done
bash slurm/analysis.sh test || failed=1
echo "test run finished at $(date -Is), failed=$failed"
exit "$failed"
