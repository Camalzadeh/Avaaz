#!/bin/bash
#SBATCH --job-name=avaaz-debug
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
nvidia-smi -L
python "$@"
