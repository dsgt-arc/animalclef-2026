#!/bin/bash
#SBATCH --job-name=sal14-hybrid-arcface
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/artifacts/slurm-%j.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --partition=b.q
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euxo pipefail

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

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
export AC_NUM_THREADS="${AC_NUM_THREADS:-32}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
unset VIRTUAL_ENV
mkdir -p "${AC_RUNTIME_ROOT}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${UV_CACHE_DIR}"

RUN_DIR="${RUN_DIR:-experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/artifacts/smoke}"
CONFIG_PATH="${CONFIG_PATH:-experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/config_smoke.yaml}"
FOLDS="${FOLDS:-0}"
mkdir -p "${RUN_DIR}"

echo "Config path: ${CONFIG_PATH}"
echo "Run dir: ${RUN_DIR}"
echo "Folds: ${FOLDS}"
echo "CPU thread budget: ${AC_NUM_THREADS}"

uv run python -u experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/hybrid_arcface_salamander.py \
  --config "${CONFIG_PATH}" \
  --folds "${FOLDS}" \
  --output-dir "${RUN_DIR}"

echo "End time: $(date)"
