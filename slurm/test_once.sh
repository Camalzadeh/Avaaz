#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -e runs/TEST_RUN.txt ]]; then
    echo "the test split was already evaluated:" >&2
    cat runs/TEST_RUN.txt >&2
    exit 1
fi
if [[ -n "$(squeue -u "${USER:-$(id -un)}" -h 2>/dev/null)" ]]; then
    echo "jobs are still in the queue; run this after they finish" >&2
    squeue -u "${USER:-$(id -un)}" >&2
    exit 1
fi

mapfile -t runs < <(bash slurm/final_runs.sh)
if ((${#runs[@]} == 0)); then
    echo "no runs under runs/ match a config in configs/" >&2
    exit 1
fi
bad=0
for run in "${runs[@]}"; do
    if [[ ! -f "$run/preds.csv" || ! -f "$run/metrics.json" ]]; then
        echo "$run has not finished training" >&2
        bad=1
    elif grep -q ",test," "$run/preds.csv"; then
        echo "$run already has test predictions" >&2
        bad=1
    fi
done
if ((bad)); then
    exit 1
fi

mkdir -p logs
stamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
tar czf "logs/val_backup_${stamp//:/}.tar.gz" runs/*/preds.csv runs/*/metrics.json
id=$(sbatch --parsable slurm/test_job.sh)
{
    echo "submitted: $stamp"
    echo "job: $id"
    echo "commit: $(git rev-parse --short HEAD)"
    echo "runs: ${#runs[@]}"
    printf '%s\n' "${runs[@]}"
} > runs/TEST_RUN.txt
cat runs/TEST_RUN.txt
echo "follow with: tail -f logs/avaaz-test-$id.out"
