#!/bin/bash
#SBATCH --job-name=ret18-sea-ar-ari
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/018-sea-turtle-autoresearch-shortlist-ari-check/artifacts/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/018-sea-turtle-autoresearch-shortlist-ari-check/artifacts/slurm-%j.err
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

RUN_ROOT="experiments/04-retrieval-graph/018-sea-turtle-autoresearch-shortlist-ari-check"
RUN_DIR_SUFFIX="${RUN_DIR_SUFFIX:-}"
OUTPUT_DIR="${RUN_ROOT}/artifacts/sea-turtle-autoresearch-shortlist-ari-check${RUN_DIR_SUFFIX}"
BASELINE_CONFIG="experiments/01-baseline/001-baseline-megadescriptor/config.yaml"
BASELINE_SUMMARY="experiments/01-baseline/001-baseline-megadescriptor/artifacts/summary.json"
SHORTLIST_ROOT="/mnt/beegfs/projects/esmit61/autoresearch-worktrees/sea_turtle"
SCRIPT_PATH="experiments/04-retrieval-graph/_autoresearch_shortlist_ari.py"
mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${SHORTLIST_ROOT}" ]]; then
  echo "Missing autoresearch Sea Turtle worktree: ${SHORTLIST_ROOT}" >&2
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

export SHORTLIST_SEA_TURTLE_XFEAT_RESCUE_BUDGET="2"
export SHORTLIST_SEA_TURTLE_XFEAT_PRIMARY_FIRST_FALLBACK_BUDGET="52"
export SHORTLIST_SEA_TURTLE_XFEAT_PRIMARY_FIRST_FALLBACK_DONOR_BUDGET="384"
export SHORTLIST_SEA_TURTLE_TAIL_IDENTITY_COMPLETION_BUDGET="28"
export SHORTLIST_SEA_TURTLE_TAIL_IDENTITY_COMPLETION_CONSENSUS_MIN="4"
export SHORTLIST_SEA_TURTLE_TAIL_IDENTITY_COMPLETION_RAW_TOPK="4"
export SHORTLIST_SEA_TURTLE_TAIL_IDENTITY_COMPLETION_MIN_RAW_HITS="2"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"
PYTHON_BIN="${UV_PROJECT_ENVIRONMENT}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing python interpreter in project environment: ${PYTHON_BIN}" >&2
  exit 1
fi

source scripts/slurm/common_job_status.sh
ac_status_init "${OUTPUT_DIR}" "018-sea-turtle-autoresearch-shortlist-ari-check" "${BASELINE_CONFIG}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

"${PYTHON_BIN}" -u "${SCRIPT_PATH}" \
  --baseline-config "${BASELINE_CONFIG}" \
  --baseline-summary "${BASELINE_SUMMARY}" \
  --output-dir "${OUTPUT_DIR}" \
  --shortlist-root "${SHORTLIST_ROOT}" \
  --dataset "SeaTurtleID2022" \
  --species-key "sea_turtle" \
  --experiment-name "018-sea-turtle-autoresearch-shortlist-ari-check" \
  --budget 300 \
  --device "cuda" \
  2>&1 | tee "${OUTPUT_DIR}/run-${SLURM_JOB_ID:-local}.log"
