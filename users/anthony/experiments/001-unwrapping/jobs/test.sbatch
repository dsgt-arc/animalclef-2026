#!/bin/bash
#SBATCH --job-name=001-test
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -t30 -qembers
#SBATCH --output=logs/slurm-test-%j.out

set -e

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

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
uv sync --extra dev

echo "Running pytest..."
uv run pytest tests/ -v --tb=short

echo "End: $(date)"
