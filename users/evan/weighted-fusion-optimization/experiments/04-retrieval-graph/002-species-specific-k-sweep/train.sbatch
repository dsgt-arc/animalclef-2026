#!/bin/bash
#SBATCH --job-name=04-rg-002
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/002-species-specific-k-sweep/artifacts/slurm-%A_%a.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/002-species-specific-k-sweep/artifacts/slurm-%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --partition=b.q
#SBATCH --array=0-25

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

AC_SCRATCH_ROOT="${SCRATCH:-$HOME/scratch}"
AC_RUNTIME_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026/runtime"
AC_RUNTIME_DIR="${AC_RUNTIME_ROOT}/${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
AC_CACHE_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026"
mkdir -p "${AC_RUNTIME_DIR}"

# Standard temp vars still need to exist so downstream tools do not fall back to the node default temp path.
export TMPDIR="${AC_RUNTIME_DIR}"
export TMP="${AC_RUNTIME_DIR}"
export TEMP="${AC_RUNTIME_DIR}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${AC_CACHE_ROOT}/.uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/scratch/.cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-clone}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME}/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${XDG_CACHE_HOME}/torch}"
unset VIRTUAL_ENV
mkdir -p "${AC_RUNTIME_ROOT}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${UV_CACHE_DIR}"

mkdir -p experiments/04-retrieval-graph/002-species-specific-k-sweep/artifacts

CONFIG_NAMES=(
  "salamander-k050-mutual-on"
  "salamander-k050-mutual-off"
  "salamander-k100-mutual-on"
  "salamander-k100-mutual-off"
  "salamander-k200-mutual-on"
  "salamander-k200-mutual-off"
  "salamander-k300-mutual-on"
  "salamander-k300-mutual-off"
  "lynx-k010-mutual-on"
  "lynx-k010-mutual-off"
  "lynx-k020-mutual-on"
  "lynx-k020-mutual-off"
  "lynx-k030-mutual-on"
  "lynx-k030-mutual-off"
  "lynx-k050-mutual-on"
  "lynx-k050-mutual-off"
  "lynx-k100-mutual-on"
  "lynx-k100-mutual-off"
  "seaturtle-k030-mutual-on"
  "seaturtle-k030-mutual-off"
  "seaturtle-k050-mutual-on"
  "seaturtle-k050-mutual-off"
  "seaturtle-k100-mutual-on"
  "seaturtle-k100-mutual-off"
  "seaturtle-k200-mutual-on"
  "seaturtle-k200-mutual-off"
)

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#CONFIG_NAMES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

CONFIG_KEY="${CONFIG_NAMES[$SLURM_ARRAY_TASK_ID]}"
CONFIG_PATH="experiments/04-retrieval-graph/002-species-specific-k-sweep/configs/${CONFIG_KEY}.yaml"
RUN_DIR="experiments/04-retrieval-graph/002-species-specific-k-sweep/artifacts/${CONFIG_KEY}"
mkdir -p "${RUN_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${RUN_DIR}" "002-species-specific-k-sweep-${CONFIG_KEY}" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

uv run python -u -m animalclef_pipeline run \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}" \
  2>&1 | tee "${RUN_DIR}/run-${SLURM_JOB_ID:-local}.log"
