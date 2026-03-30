#!/bin/bash
#SBATCH --job-name=ac26-ret11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/slurm-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

AC_SCRATCH_ROOT="${SCRATCH:-$HOME/scratch}"
AC_RUNTIME_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026/runtime"
AC_RUNTIME_DIR="${AC_RUNTIME_ROOT}/${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
AC_CACHE_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026"
mkdir -p "${AC_RUNTIME_DIR}"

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

CONFIG_PATH="${CONFIG_PATH:-experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/configs/salamander-miew-squarepad.yaml}"
CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
VARIANT_NAMES=(
  "rrf-2x2-o025-center"
  "rrf-3x3-o025-center"
)
VARIANT_ARGS=(
  "--tile-grid 2x2 --tile-overlap 0.25 --fuse-mode rrf --add-center-tile"
  "--tile-grid 3x3 --tile-overlap 0.25 --fuse-mode rrf --add-center-tile"
)
VARIANT_INDEX="${SLURM_ARRAY_TASK_ID:-${VARIANT_INDEX:-0}}"
if (( VARIANT_INDEX < 0 || VARIANT_INDEX >= ${#VARIANT_NAMES[@]} )); then
  echo "Invalid VARIANT_INDEX=${VARIANT_INDEX} for ${#VARIANT_NAMES[@]} presets." >&2
  exit 1
fi
VARIANT_NAME="${VARIANT_NAME:-${VARIANT_NAMES[$VARIANT_INDEX]}}"
EXTRA_ARGS="${EXTRA_ARGS:-${VARIANT_ARGS[$VARIANT_INDEX]}}"
RUN_DIR="${OUTPUT_DIR:-experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/artifacts/${CONFIG_STEM}-${VARIANT_NAME}}"
mkdir -p "${RUN_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${RUN_DIR}" "ac26-ret11" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

echo "Config: ${CONFIG_PATH}"
echo "Variant: ${VARIANT_NAME}"
echo "Output dir: ${RUN_DIR}"
echo "Extra args: ${EXTRA_ARGS}"

CMD=(
  uv run python -u
  experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/scripts/run_tiled_global_shortlist_audit.py
  --config "${CONFIG_PATH}"
  --output-dir "${RUN_DIR}"
  --protocol full_labeled_train
  --b-values 10 20 50 100 300
)

# shellcheck disable=SC2206
EXTRA_ARR=($EXTRA_ARGS)
CMD+=("${EXTRA_ARR[@]}")
"${CMD[@]}"
