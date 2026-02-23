#!/bin/bash
#SBATCH --job-name=000-template
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/000-template/artifacts/slurm-%j.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/000-template/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --partition=b.q
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00

# Exit on error
set -e

# Print job info
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Navigate to repository root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

# PACE/uv settings
if [[ -n "${SLURM_JOB_ID:-}" && -n "${TMPDIR:-}" ]]; then
  export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
else
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
fi
export UV_LINK_MODE=copy

# Keep Python multiprocessing temp files off /scratch
PROJECT_TMP_DIR="/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/000-template/artifacts/tmp/${SLURM_JOB_ID:-local}"
mkdir -p "${PROJECT_TMP_DIR}"
export TMPDIR="${PROJECT_TMP_DIR}"
export TMP="${PROJECT_TMP_DIR}"
export TEMP="${PROJECT_TMP_DIR}"

# Optional cache placement on scratch
export HF_HOME=~/scratch/.cache/huggingface
export TORCH_HOME=~/scratch/.cache/torch

# Make sure output directory exists
mkdir -p experiments/000-template/artifacts

# Run clustering pipeline
uv run python -m animalclef_pipeline.main \
    --config experiments/000-template/config.yaml \
    --output-dir experiments/000-template/artifacts

echo "End time: $(date)"
