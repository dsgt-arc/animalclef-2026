#!/bin/bash
#SBATCH --job-name=ret17-lynx-ar-ari
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/017-lynx-autoresearch-shortlist-ari-check/artifacts/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/017-lynx-autoresearch-shortlist-ari-check/artifacts/slurm-%j.err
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

RUN_ROOT="experiments/04-retrieval-graph/017-lynx-autoresearch-shortlist-ari-check"
RUN_DIR_SUFFIX="${RUN_DIR_SUFFIX:-}"
OUTPUT_DIR="${RUN_ROOT}/artifacts/lynx-autoresearch-shortlist-ari-check${RUN_DIR_SUFFIX}"
BASELINE_CONFIG="experiments/01-baseline/001-baseline-megadescriptor/config.yaml"
BASELINE_SUMMARY="experiments/01-baseline/001-baseline-megadescriptor/artifacts/summary.json"
SHORTLIST_ROOT="/mnt/beegfs/projects/esmit61/autoresearch-worktrees/lynx"
SCRIPT_PATH="experiments/04-retrieval-graph/_autoresearch_shortlist_ari.py"
mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${SHORTLIST_ROOT}" ]]; then
  echo "Missing autoresearch Lynx worktree: ${SHORTLIST_ROOT}" >&2
  exit 1
fi
if [[ ! -f "${BASELINE_CONFIG}" ]]; then
  echo "Missing baseline config: ${BASELINE_CONFIG}" >&2
  exit 1
fi
if [[ ! -f "${BASELINE_SUMMARY}" ]]; then
  echo "Missing baseline summary: ${BASELINE_SUMMARY}" >&2
  exit 1
fi

export SHORTLIST_MODEL_NAME="conservationxlabs/miewid-msv3"
export SHORTLIST_AUX_MODEL_NAME="hf-hub:BVRA/MegaDescriptor-L-384"
export SHORTLIST_AUX_MODEL_WEIGHT="0.21"
export SHORTLIST_AUX_ADAPTIVE_MODE="score_curve_area"
export SHORTLIST_AUX_ADAPTIVE_ALPHA="0.10"
export SHORTLIST_AUX_ADAPTIVE_CAP="0.06"
export SHORTLIST_AUX_ADAPTIVE_TOPK="64"
export SHORTLIST_PRIMARY_TTA_HFLIP="1"
export SHORTLIST_AUX_TTA_HFLIP="0"
export SHORTLIST_PRIMARY_POWER="0.75"
export SHORTLIST_AUX_POWER="0.75"
export SHORTLIST_AUX_IMAGE_PREPROCESS_MODE="crop_black"
export SHORTLIST_AUX_IMAGE_PREPROCESS_THRESHOLD="8"
export SHORTLIST_AUX_IMAGE_PREPROCESS_PADDING="0"
export SHORTLIST_LOCAL_RERANK_MODE="identity_tail_disk_anchor_contract"
export SHORTLIST_LOCAL_RERANK_TOPK="512"
export SHORTLIST_LOCAL_RERANK_MAX_SIDE="512"
export SHORTLIST_LOCAL_RERANK_KEEP_HEAD="190"
export SHORTLIST_LOCAL_RERANK_SEED_HEAD="240"
export SHORTLIST_LOCAL_RERANK_TAIL_DOMINANT_MIN_COUNT="31"
export SHORTLIST_LOCAL_RERANK_TAIL_MAX_UNIQUE_IDS="2"
export SHORTLIST_LOCAL_RERANK_HEAD_FALLBACK_TOPK="2"
export SHORTLIST_LOCAL_RERANK_DISK_ANCHOR_MIN_AUX_WEIGHT="0.19"
export SHORTLIST_LOCAL_RERANK_DISK_ANCHOR_MAX_AUX_WEIGHT="0.21"
export SHORTLIST_LOCAL_RERANK_REPS_PER_IDENTITY="2"
export SHORTLIST_EMBEDDING_CACHE_DIR="/mnt/beegfs/projects/esmit61/autoresearch-worktrees/lynx/runtime/artifacts/embedding-cache"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"
PYTHON_BIN="${UV_PROJECT_ENVIRONMENT}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing python interpreter in project environment: ${PYTHON_BIN}" >&2
  exit 1
fi

source scripts/slurm/common_job_status.sh
ac_status_init "${OUTPUT_DIR}" "017-lynx-autoresearch-shortlist-ari-check" "${BASELINE_CONFIG}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

"${PYTHON_BIN}" -u "${SCRIPT_PATH}" \
  --baseline-config "${BASELINE_CONFIG}" \
  --baseline-summary "${BASELINE_SUMMARY}" \
  --output-dir "${OUTPUT_DIR}" \
  --shortlist-root "${SHORTLIST_ROOT}" \
  --dataset "LynxID2025" \
  --species-key "lynx" \
  --experiment-name "017-lynx-autoresearch-shortlist-ari-check" \
  --budget 300 \
  --device "cuda" \
  2>&1 | tee "${OUTPUT_DIR}/run-${SLURM_JOB_ID:-local}.log"
