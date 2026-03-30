#!/bin/bash
#SBATCH -J ac26-clust01-launch
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/slurm-launch-%j.err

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

RUN_DIR="experiments/08-clustering/001-salamander-aliked-b050-backend-sweep"
CONFIG_DIR="${RUN_DIR}/configs"
SAVE_DIR_ROOT="${RUN_DIR}/artifacts/cross_val"
ART_DIR="${RUN_DIR}/artifacts/launches/default"
SUBMITTED_JOBS_FILE="${ART_DIR}/submitted_jobs.tsv"
RUNNER_SCRIPT="experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch"
CONFIG_NAMES_CSV="${CONFIG_NAMES_CSV:-}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "${ART_DIR}" "${SAVE_DIR_ROOT}"
: > "${SUBMITTED_JOBS_FILE}"

AVAILABLE_CONFIGS=(
  "components-k300-b050-aliked-platt"
  "agglo-k300-b050-aliked-platt"
  "hdbscan-k300-b050-aliked-platt"
)

SELECTED_CONFIGS=()
if [[ -n "${CONFIG_NAMES_CSV}" ]]; then
  IFS=',' read -r -a REQUESTED <<< "${CONFIG_NAMES_CSV}"
  for requested in "${REQUESTED[@]}"; do
    requested="$(echo "${requested}" | xargs)"
    if [[ -z "${requested}" ]]; then
      continue
    fi
    found=0
    for available in "${AVAILABLE_CONFIGS[@]}"; do
      if [[ "${requested}" == "${available}" ]]; then
        SELECTED_CONFIGS+=("${available}")
        found=1
        break
      fi
    done
    if [[ "${found}" -ne 1 ]]; then
      echo "Unknown config requested via CONFIG_NAMES_CSV: ${requested}" >&2
      echo "Available configs: ${AVAILABLE_CONFIGS[*]}" >&2
      exit 1
    fi
  done
else
  SELECTED_CONFIGS=("${AVAILABLE_CONFIGS[@]}")
fi

if (( ${#SELECTED_CONFIGS[@]} == 0 )); then
  echo "No configs selected for submission." >&2
  exit 1
fi

for run_name in "${SELECTED_CONFIGS[@]}"; do
  config_path="${CONFIG_DIR}/${run_name}.yaml"
  variant_output_dir="${SAVE_DIR_ROOT}/${run_name}"
  mkdir -p "${variant_output_dir}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    job_id="dry-run"
    echo "DRY RUN: sbatch --export=ALL,CONFIG_PATH=${config_path},RUN_NAME=${run_name},RUN_DIR=${variant_output_dir} ${RUNNER_SCRIPT}"
  else
    job_id="$(sbatch --parsable \
      --export=ALL,CONFIG_PATH="${config_path}",RUN_NAME="${run_name}",RUN_DIR="${variant_output_dir}" \
      "${RUNNER_SCRIPT}")"
    echo "Submitted ${run_name}: ${job_id}"
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "${job_id}" "${run_name}" "${config_path}" "${variant_output_dir}" "${RUNNER_SCRIPT}" >> "${SUBMITTED_JOBS_FILE}"
done

echo "Selected variants: ${#SELECTED_CONFIGS[@]}"
echo "Submitted jobs file: ${SUBMITTED_JOBS_FILE}"
