#!/bin/bash
#SBATCH --job-name=011-salamander-agglo-fast
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/salamander/011-agglo-only-fast-run/artifacts/slurm-%j.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/salamander/011-agglo-only-fast-run/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2:30:00
#SBATCH --partition=b.q
#SBATCH --exclude=node01

set -euxo pipefail

export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=default

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

if [[ -n "${SLURM_JOB_ID:-}" && -n "${TMPDIR:-}" ]]; then
  export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
else
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
fi
export UV_LINK_MODE=copy

# Use a short temp path for multiprocessing Unix sockets.
PROJECT_TMP_DIR="/tmp/animalclef-${USER:-user}-${SLURM_JOB_ID:-local}"
mkdir -p "${PROJECT_TMP_DIR}"
export TMPDIR="${PROJECT_TMP_DIR}"
export TMP="${PROJECT_TMP_DIR}"
export TEMP="${PROJECT_TMP_DIR}"

export HF_HOME=~/scratch/.cache/huggingface
export TORCH_HOME=~/scratch/.cache/torch

mkdir -p experiments/salamander/011-agglo-only-fast-run/artifacts

uv run python -u -m animalclef_pipeline.main \
    --config experiments/salamander/011-agglo-only-fast-run/config.yaml \
    --output-dir experiments/salamander/011-agglo-only-fast-run/artifacts \
    2>&1 | tee "experiments/salamander/011-agglo-only-fast-run/artifacts/run-${SLURM_JOB_ID}.log"

echo "End time: $(date)"
