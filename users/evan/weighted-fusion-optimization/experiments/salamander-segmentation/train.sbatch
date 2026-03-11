#!/bin/bash
#SBATCH --job-name=sal-seg-y26
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/salamander-segmentation/artifacts/slurm-train-%j.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/salamander-segmentation/artifacts/slurm-train-%j.err
#SBATCH --nodes=1
#SBATCH --partition=b.q
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00

set -euo pipefail

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start time: $(date)"

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

if [[ -n "${SLURM_JOB_ID:-}" && -n "${TMPDIR:-}" ]]; then
  export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
else
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
fi
export UV_LINK_MODE=copy
export HF_HOME=~/scratch/.cache/huggingface
export TORCH_HOME=~/scratch/.cache/torch

PROJECT_TMP_DIR="/tmp/esmit61-sal-seg/${SLURM_JOB_ID:-local}"
mkdir -p "${PROJECT_TMP_DIR}"
export TMPDIR="${PROJECT_TMP_DIR}"
export TMP="${PROJECT_TMP_DIR}"
export TEMP="${PROJECT_TMP_DIR}"

mkdir -p experiments/salamander-segmentation/artifacts

uv run python experiments/salamander-segmentation/prepare_dataset.py

uv run python experiments/salamander-segmentation/train_yolo26.py \
  --device 0 \
  --epochs 100 \
  --batch 16 \
  --workers 8

echo "End time: $(date)"
