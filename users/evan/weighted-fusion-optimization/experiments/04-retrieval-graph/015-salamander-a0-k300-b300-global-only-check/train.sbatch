#!/bin/bash
#SBATCH --job-name=ret15-sal-k300
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-salamander-a0-k300-b300-global-only-check/artifacts/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-salamander-a0-k300-b300-global-only-check/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --partition=b.q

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

RUN_ROOT="experiments/04-retrieval-graph/015-salamander-a0-k300-b300-global-only-check"
CONFIG_PATH="${RUN_ROOT}/config.yaml"
RUN_DIR_SUFFIX="${RUN_DIR_SUFFIX:-}"
OUTPUT_DIR="${RUN_ROOT}/artifacts/salamander-a0-k300-b300-global-only${RUN_DIR_SUFFIX}"
BASELINE_DIR="experiments/01-baseline/001-baseline-megadescriptor/artifacts"
COMPARE_SCRIPT="experiments/02-preprocessing/005-salamander-spot-baseline-comparison/scripts/compare_against_baseline.py"
mkdir -p "${OUTPUT_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${OUTPUT_DIR}" "015-salamander-a0-k300-b300-global-only-check" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

uv run python -u -m animalclef_pipeline run \
  --config "${CONFIG_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  2>&1 | tee "${OUTPUT_DIR}/run-${SLURM_JOB_ID:-local}.log"

uv run python "${COMPARE_SCRIPT}" \
  --baseline-dir "${BASELINE_DIR}" \
  --candidate-dir "${OUTPUT_DIR}" \
  --dataset "SalamanderID2025" \
  --output-json "${OUTPUT_DIR}/comparison_vs_001-baseline-megadescriptor.json" \
  --output-md "${OUTPUT_DIR}/comparison_vs_001-baseline-megadescriptor.md"
