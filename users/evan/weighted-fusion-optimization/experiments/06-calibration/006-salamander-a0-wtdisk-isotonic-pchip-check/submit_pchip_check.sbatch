#!/bin/bash
#SBATCH -J ac26-sal30-cv
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/slurm-%x-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/slurm-%x-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

RUN_DIR="experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check"
CONFIG_NAME="${CONFIG_NAME:?Set CONFIG_NAME to wtdisk-matches-platt, wtdisk-matches-isotonic, or wtdisk-matches-isotonic-pchip}"

case "${CONFIG_NAME}" in
  wtdisk-matches-platt|wtdisk-matches-isotonic|wtdisk-matches-isotonic-pchip)
    ;;
  *)
    echo "Unsupported CONFIG_NAME: ${CONFIG_NAME}" >&2
    exit 1
    ;;
esac

CONFIG_PATH="${RUN_DIR}/configs/${CONFIG_NAME}.yaml"
OUTPUT_DIR="${RUN_DIR}/artifacts/cross_val/${CONFIG_NAME}"
RUN_NAME="${CONFIG_NAME}"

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
mkdir -p "${AC_RUNTIME_ROOT}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${UV_CACHE_DIR}" "${OUTPUT_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${OUTPUT_DIR}" "${RUN_NAME}" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

uv run python -u -m animalclef_pipeline cross-val \
  --config "${CONFIG_PATH}" \
  --output-dir "${OUTPUT_DIR}"
