#!/bin/bash
#SBATCH --job-name=all-001-desc-matcher
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/all/001-descriptor-matcher-ari/artifacts/slurm-%A_%a.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/all/001-descriptor-matcher-ari/artifacts/slurm-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --partition=b.q
#SBATCH --array=0-6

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

# Keep multiprocessing Unix sockets on a short path.
PROJECT_TMP_DIR="/tmp/animalclef-${USER:-user}-${SLURM_JOB_ID:-local}"
mkdir -p "${PROJECT_TMP_DIR}"
export TMPDIR="${PROJECT_TMP_DIR}"
export TMP="${PROJECT_TMP_DIR}"
export TEMP="${PROJECT_TMP_DIR}"

export HF_HOME=~/scratch/.cache/huggingface
export TORCH_HOME=~/scratch/.cache/torch

mkdir -p experiments/all/001-descriptor-matcher-ari/artifacts

CONFIG_NAMES=(
  "global-only"
  "wt-superpoint"
  "wt-aliked"
  "wt-disk"
  "kornia-keynet"
  "kornia-disk"
  "mixed-all"
)

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#CONFIG_NAMES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

CONFIG_KEY="${CONFIG_NAMES[$SLURM_ARRAY_TASK_ID]}"
CONFIG_PATH="experiments/all/001-descriptor-matcher-ari/configs/${CONFIG_KEY}.yaml"
RUN_DIR="experiments/all/001-descriptor-matcher-ari/artifacts/${CONFIG_KEY}"
mkdir -p "${RUN_DIR}"

echo "Config key: ${CONFIG_KEY}"
echo "Config path: ${CONFIG_PATH}"
echo "Output dir: ${RUN_DIR}"

uv run python -u -m animalclef_pipeline.main \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}" \
  2>&1 | tee "${RUN_DIR}/run-${SLURM_JOB_ID}.log"

echo "End time: $(date)"
