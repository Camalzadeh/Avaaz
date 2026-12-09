#!/bin/bash
#SBATCH --job-name=avaaz-landmarks
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
gles_dir="$HOME/gles/root/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$gles_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
shards="${AVAAZ_LANDMARK_SHARDS:-6}"
if [[ ! "$shards" =~ ^[1-6]$ ]]; then
    echo "AVAAZ_LANDMARK_SHARDS must be between 1 and 6" >&2
    exit 2
fi

pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; exit 143' TERM INT
for ((index=0; index<shards; index++)); do
    python scripts/07_landmarks_all.py "$@" --skip-existing --shard "$index/$shards" &
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then
    echo "A landmark shard failed. Rerun this job to resume." >&2
    exit 1
fi
python scripts/07_landmarks_all.py "$@" --merge-reports "$shards"
