#!/bin/bash
#SBATCH --job-name=001-test
#SBATCH --output=artifacts/slurm-test-%j.out
#SBATCH --error=artifacts/slurm-test-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=0:30:00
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

# Install dependencies (including dev dependencies for pytest)
echo "Installing dependencies with uv..."
uv sync --extra dev

# Run tests
echo "Running pytest..."
uv run pytest tests/ -v --tb=short

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="
