#!/bin/bash
#SBATCH --job-name=01-base-mega
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/artifacts/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --partition=b.q

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

if [[ -n "${SLURM_JOB_ID:-}" && -n "${TMPDIR:-}" ]]; then
  export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
else
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
fi
export UV_LINK_MODE=copy

PROJECT_TMP_DIR="/tmp/animalclef-${USER:-user}-${SLURM_JOB_ID:-local}"
mkdir -p "${PROJECT_TMP_DIR}"
export TMPDIR="${PROJECT_TMP_DIR}"
export TMP="${PROJECT_TMP_DIR}"
export TEMP="${PROJECT_TMP_DIR}"

export HF_HOME=~/scratch/.cache/huggingface
export TORCH_HOME=~/scratch/.cache/torch

mkdir -p experiments/01-baseline/001-baseline-megadescriptor/artifacts

uv run python -u -m animalclef_pipeline.main \
  --config experiments/01-baseline/001-baseline-megadescriptor/config.yaml \
  --output-dir experiments/01-baseline/001-baseline-megadescriptor/artifacts \
  2>&1 | tee "experiments/01-baseline/001-baseline-megadescriptor/artifacts/run-${SLURM_JOB_ID}.log"
