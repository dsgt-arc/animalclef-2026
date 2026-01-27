#!/bin/bash
#SBATCH --job-name=001-normals
#SBATCH --output=artifacts/slurm-normals-%j.out
#SBATCH --error=artifacts/slurm-normals-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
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
# Home disk is limited to 20GB - use scratch for venv and caches
scratch_dir=$(realpath ~/scratch/animalclef-2026)
mkdir -p $scratch_dir

# Put venv on local NVMe during job execution for faster package loading
export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv

# Use copy mode to avoid hardlink failures between scratch and tmpdir filesystems
export UV_LINK_MODE=copy

# Set HuggingFace/model caches to scratch
export HF_HOME=$scratch_dir/.cache/huggingface
export TORCH_HOME=$scratch_dir/.cache/torch

echo "UV_PROJECT_ENVIRONMENT: $UV_PROJECT_ENVIRONMENT"
echo "HF_HOME: $HF_HOME"
echo "TORCH_HOME: $TORCH_HOME"

# Navigate to experiment directory
cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping

# Create artifacts directory for this job
mkdir -p artifacts

# Install dependencies
echo "Installing dependencies with uv..."
uv sync

# Run normal extraction
echo "Extracting surface normals..."
uv run python scripts/extract_normals.py extract \
    --visualize

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="
