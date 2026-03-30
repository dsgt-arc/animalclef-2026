#!/bin/bash
#SBATCH --job-name=009-dual-shortlist
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts/slurm-%A_%a.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts/slurm-%A_%a.err
#SBATCH --array=0-11%4
#SBATCH --nodes=1
#SBATCH --partition=b.q
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=6:00:00

set -euxo pipefail

echo "Job ID: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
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
unset VIRTUAL_ENV
mkdir -p "${AC_RUNTIME_ROOT}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${UV_CACHE_DIR}"

CONFIGS=(
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/salamander-mega-squarepad.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/salamander-miew-squarepad.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/salamander-dual-simfuse-squarepad.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/salamander-dual-concat-squarepad.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/lynx-mega-cropblack-hflip.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/lynx-miew-cropblack-hflip.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/lynx-dual-simfuse-cropblack-hflip.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/lynx-dual-concat-cropblack-hflip.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/seaturtle-mega-raw.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/seaturtle-miew-raw.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/seaturtle-dual-simfuse-raw.yaml"
  "experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs/seaturtle-dual-concat-raw.yaml"
)

CONFIG_PATH="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_DIR="experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts/${CONFIG_STEM}"
COMBINE_MODE="similarity_fuse"
if [[ "${CONFIG_STEM}" == *"-concat"* ]]; then
  COMBINE_MODE="concat"
fi
mkdir -p "${RUN_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${RUN_DIR}" "009-dual-shortlist" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

uv run python -u \
  experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/scripts/run_shortlist_coverage_audit.py \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}" \
  --protocol full_labeled_train \
  --b-values 10 20 50 100 300 \
  --combine-mode "${COMBINE_MODE}"

echo "End time: $(date)"
