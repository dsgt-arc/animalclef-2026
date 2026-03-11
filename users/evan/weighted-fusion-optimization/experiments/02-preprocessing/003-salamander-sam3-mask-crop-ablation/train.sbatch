#!/bin/bash
#SBATCH --job-name=02-emb-seg
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/slurm-%A_%a.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/slurm-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --partition=b.q
#SBATCH --array=0-3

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
mkdir -p experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts

CONFIG_NAMES=(
  "control-raw"
  "salamander-sam3-mask-crop"
  "salamander-sam3-mask-crop-square-pad"
  "salamander-sam3-mask-crop-square-pad-fullframe"
)

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#CONFIG_NAMES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

CONFIG_KEY="${CONFIG_NAMES[$SLURM_ARRAY_TASK_ID]}"
CONFIG_PATH="experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/configs/${CONFIG_KEY}.yaml"
RUN_DIR="experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/${CONFIG_KEY}"
mkdir -p "${RUN_DIR}"

uv run python -u -m animalclef_pipeline.main \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}" \
  2>&1 | tee "${RUN_DIR}/run-${SLURM_JOB_ID}.log"
