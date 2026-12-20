#!/bin/bash
#SBATCH --job-name=avaaz_future
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=26
#SBATCH --mem=96G
#SBATCH --output=/data/teams/team11/future/logs/job-%j.out

source /data/teams/team11/venv/bin/activate
cd /data/teams/team11/future
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
nvidia-smi -L
python sched.py
echo "finished at $(date -Is)"
