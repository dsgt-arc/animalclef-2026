#!/bin/bash
#SBATCH -J ac26-sal-kaggle
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -p b.q
#SBATCH --array=0-2%3
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/003-salamander-anchor-challengers/slurm-%A_%a.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/003-salamander-anchor-challengers/slurm-%A_%a.err

set -euxo pipefail

# Usage:
#   sbatch experiments/10-species-specialized/003-salamander-anchor-challengers/run_submission_triplet.sbatch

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

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    RUN_NAME="001-baseline-megadescriptor-a0-submission"
    CONFIG_PATH="experiments/11-ensembles/001-salamander-baseline-row-merge/configs/001-baseline-megadescriptor-submission.yaml"
    RUN_DIR="experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/001-baseline-megadescriptor-submission"
    ;;
  1)
    RUN_NAME="salamander-anchor-le448-kp1536-submission"
    CONFIG_PATH="experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-submission.yaml"
    RUN_DIR="experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536"
    ;;
  2)
    RUN_NAME="salamander-anchor-le448-kp1536-rawavg-submission"
    CONFIG_PATH="experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-rawavg-submission.yaml"
    RUN_DIR="experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536-rawavg"
    ;;
  *)
    echo "Unsupported SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac

echo "Job ID: ${SLURM_JOB_ID}"
echo "Array Task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start time: $(date)"
echo "Run name: ${RUN_NAME}"
echo "Config: ${CONFIG_PATH}"
echo "Output dir: ${RUN_DIR}"

mkdir -p "${RUN_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${RUN_DIR}" "${RUN_NAME}" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

uv run python -u -m animalclef_pipeline run \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}"

echo "End time: $(date)"
