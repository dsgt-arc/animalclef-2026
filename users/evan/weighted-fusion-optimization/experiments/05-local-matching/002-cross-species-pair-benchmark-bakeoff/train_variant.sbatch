#!/bin/bash
#SBATCH -J ac26-mat01
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 24:00:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/slurm-%A_%a.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/slurm-%A_%a.err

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

RUN_DIR="${RUN_DIR:-experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff}"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"

if [[ ! -f "${SELECTED_VARIANTS_FILE}" ]]; then
  echo "Missing selected variants file: ${SELECTED_VARIANTS_FILE}" >&2
  exit 1
fi

readarray -t VARIANT_ROWS < "${SELECTED_VARIANTS_FILE}"
if (( ${#VARIANT_ROWS[@]} == 0 )); then
  echo "No variants found in ${SELECTED_VARIANTS_FILE}" >&2
  exit 1
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "SLURM_ARRAY_TASK_ID is required." >&2
  exit 1
fi
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#VARIANT_ROWS[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} for ${#VARIANT_ROWS[@]} variants." >&2
  exit 1
fi

IFS=$'\t' read -r DATASET SPECIES_SLUG STAGE CHANNEL_NAME CONFIG_PATH OUTPUT_DIR <<< "${VARIANT_ROWS[$SLURM_ARRAY_TASK_ID]}"
RUN_LOG="${OUTPUT_DIR}/run-${SLURM_JOB_ID:-local}.log"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Missing generated config: ${CONFIG_PATH}" >&2
  exit 1
fi

rm -rf "${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${OUTPUT_DIR}" "002-mat01-${SPECIES_SLUG}-${STAGE}-${CHANNEL_NAME}" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

echo "=== dataset=${DATASET} stage=${STAGE} channel=${CHANNEL_NAME} ===" | tee -a "${RUN_LOG}"

uv run python -u -m animalclef_pipeline pair-bench \
  --config "${CONFIG_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  2>&1 | tee -a "${RUN_LOG}"
