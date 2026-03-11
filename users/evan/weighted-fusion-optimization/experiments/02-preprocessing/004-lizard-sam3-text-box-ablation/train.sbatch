#!/bin/bash
#SBATCH --job-name=02-pre-sam3
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/slurm-%A_%a.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/slurm-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --partition=b.q
#SBATCH --array=0-1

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
export YOLO_CONFIG_DIR=~/scratch/animalclef-2026/.config/Ultralytics
mkdir -p "${YOLO_CONFIG_DIR}"

mkdir -p experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts

CONFIG_NAMES=("control-raw" "lizard-sam3-mask-crop-text-box")

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#CONFIG_NAMES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

CONFIG_KEY="${CONFIG_NAMES[$SLURM_ARRAY_TASK_ID]}"
CONFIG_PATH="experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/configs/${CONFIG_KEY}.yaml"
RUN_DIR="experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/artifacts/${CONFIG_KEY}"
mkdir -p "${RUN_DIR}"

uv run python -u -m animalclef_pipeline.main \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}" \
  2>&1 | tee "${RUN_DIR}/run-${SLURM_JOB_ID}.log"
