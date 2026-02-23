#!/bin/bash
#SBATCH --job-name=002-salamander-b-sweep
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/salamander/002-b-sweep/artifacts/slurm-%A_%a.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/salamander/002-b-sweep/artifacts/slurm-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --partition=b.q
#SBATCH --array=0-2

set -euxo pipefail

export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=default

echo "Job ID: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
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

mkdir -p experiments/salamander/002-b-sweep/artifacts

B_VALUES=(25 50 100)
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#B_VALUES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

B="${B_VALUES[$SLURM_ARRAY_TASK_ID]}"
B_PADDED="$(printf "%03d" "${B}")"
CONFIG_PATH="experiments/salamander/002-b-sweep/configs/b${B_PADDED}.yaml"
RUN_DIR="experiments/salamander/002-b-sweep/artifacts/b${B_PADDED}"
mkdir -p "${RUN_DIR}"

echo "Running retrieval.b=${B}"
echo "Config: ${CONFIG_PATH}"
echo "Output dir: ${RUN_DIR}"

uv run python -u -m animalclef_pipeline.main \
    --config "${CONFIG_PATH}" \
    --output-dir "${RUN_DIR}" \
    2>&1 | tee "${RUN_DIR}/run-${SLURM_JOB_ID}.log"

echo "End time: $(date)"
