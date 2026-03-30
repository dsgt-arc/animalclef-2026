#!/bin/bash
#SBATCH -J ac26-sal13-compare
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization/slurm-compare-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization/slurm-compare-%j.err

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

RUN_DIR="${RUN_DIR:-experiments/10-species-specialized/001-salamander-orientation-canonicalization}"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts/discovery}"
DATASET="${DATASET:-SalamanderID2025}"
SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.txt}"
LOG_PATH="${ART_DIR}/compare-${SLURM_JOB_ID:-local}.log"

if [[ ! -f "${SELECTED_VARIANTS_FILE}" ]]; then
  echo "Missing selected variants file: ${SELECTED_VARIANTS_FILE}" >&2
  exit 1
fi

readarray -t CONFIG_NAMES < "${SELECTED_VARIANTS_FILE}"
if (( ${#CONFIG_NAMES[@]} == 0 )); then
  echo "No variants found in ${SELECTED_VARIANTS_FILE}" >&2
  exit 1
fi

COMPARE_ARGS=()
for config_key in "${CONFIG_NAMES[@]}"; do
  if [[ ! -f "${ART_DIR}/${config_key}/summary.json" ]]; then
    echo "Missing summary for ${config_key}: ${ART_DIR}/${config_key}/summary.json" >&2
    exit 1
  fi
  COMPARE_ARGS+=(--variant "${config_key}=${ART_DIR}/${config_key}")
done

mkdir -p "${ART_DIR}"

uv run python "${RUN_DIR}/scripts/compare_orientation_variants.py" \
  "${COMPARE_ARGS[@]}" \
  --dataset "${DATASET}" \
  --output-json "${ART_DIR}/comparison_orientation_variants.json" \
  --output-md "${ART_DIR}/comparison_orientation_variants.md" \
  2>&1 | tee "${LOG_PATH}"
