#!/bin/bash
#SBATCH -J ac26-spot-short
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -p b.q
#SBATCH -o experiments/02-preprocessing/005-salamander-spot-baseline-comparison/slurm-shortlist-%j.out
#SBATCH -e experiments/02-preprocessing/005-salamander-spot-baseline-comparison/slurm-shortlist-%j.err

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

CONFIG_A="${CONFIG_A:-experiments/02-preprocessing/005-salamander-spot-baseline-comparison/config.yaml}"
CONFIG_B="${CONFIG_B:-experiments/02-preprocessing/005-salamander-spot-baseline-comparison/configs/megadescriptor-pad.yaml}"
OUT_DIR="${OUT_DIR:-experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/shortlist-recall-global-compare}"

uv run python \
  experiments/02-preprocessing/005-salamander-spot-baseline-comparison/scripts/compare_shortlist_recall_global_variants.py \
  --config-a "${CONFIG_A}" \
  --config-b "${CONFIG_B}" \
  --out-dir "${OUT_DIR}"
