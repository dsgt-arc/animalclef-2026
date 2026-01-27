#!/bin/bash
#SBATCH --job-name=001-train-uv
#SBATCH --output=artifacts/slurm-train-%j.out
#SBATCH --error=artifacts/slurm-train-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --partition=gpu

# Exit on error
set -e

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "=========================================="

# Setup environment for PACE cluster
scratch_dir=$(realpath ~/scratch/animalclef-2026)
mkdir -p $scratch_dir

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export HF_HOME=$scratch_dir/.cache/huggingface
export TORCH_HOME=$scratch_dir/.cache/torch

echo "UV_PROJECT_ENVIRONMENT: $UV_PROJECT_ENVIRONMENT"
echo "HF_HOME: $HF_HOME"
echo "TORCH_HOME: $TORCH_HOME"

# Navigate to experiment directory
cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping

# Create artifacts directory
mkdir -p artifacts

# Install dependencies
echo "Installing dependencies with uv..."
uv sync

# Run UV mapping training
echo "Training UV mapping networks..."
uv run python scripts/train_uv.py train \
    --save-textures \
    --verbose

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="
