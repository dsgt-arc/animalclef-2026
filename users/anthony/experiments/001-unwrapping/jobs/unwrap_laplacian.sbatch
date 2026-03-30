#!/bin/bash
#SBATCH --job-name=001-laplacian
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH -t60 -qembers
#SBATCH --array=0-9
#SBATCH --output=logs/slurm-laplacian-%A_%a.out

set -e

echo "Job ID: $SLURM_JOB_ID | Array Task: $SLURM_ARRAY_TASK_ID | Node: $SLURM_NODELIST | Start: $(date)"

# Setup environment for PACE cluster
scratch_dir=$(realpath ~/scratch/animalclef-2026)
mkdir -p $scratch_dir

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export HF_HOME=$scratch_dir/.cache/huggingface
export TORCH_HOME=$scratch_dir/.cache/torch

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
mkdir -p artifacts logs

echo "Installing dependencies..."
uv sync

echo "Running Laplacian UV unwrapping (shard $SLURM_ARRAY_TASK_ID of 10)..."
uv run python scripts/unwrap_laplacian.py unwrap \
    --shard-index "$SLURM_ARRAY_TASK_ID" \
    --num-shards 10 \
    --workers 8 \
    --verbose

echo "End: $(date)"
