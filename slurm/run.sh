#!/bin/bash
#SBATCH --job-name=avaaz
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
echo "commit $(git rev-parse --short HEAD)"
nvidia-smi -L
python "$@"
echo "finished at $(date -Is)"
