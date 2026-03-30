#!/bin/bash
#SBATCH -J ac26-body-score
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -p b.q
#SBATCH -o experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/slurm-%j.out
#SBATCH -e experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/slurm-%j.err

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

RUN_DIR="experiments/02-preprocessing/006-salamander-aliked-body-score-ablation"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
LOG_PATH="${ART_DIR}/run-${SLURM_JOB_ID:-local}.log"
SUMMARY_PATH="${ART_DIR}/summary.json"
BASELINE_DIR="experiments/01-baseline/001-baseline-megadescriptor/artifacts"
BASELINE_COMPARE_SCRIPT="experiments/02-preprocessing/005-salamander-spot-baseline-comparison/scripts/compare_against_baseline.py"
BODY_RATIO_CONFIG="${BODY_RATIO_CONFIG:-${RUN_DIR}/config.yaml}"
RAW_COUNT_CONFIG="${RAW_COUNT_CONFIG:-${RUN_DIR}/configs/raw-count.yaml}"
RAW_RATIO_CONFIG="${RAW_RATIO_CONFIG:-${RUN_DIR}/configs/raw-ratio.yaml}"
BODY_COUNT_CONFIG="${BODY_COUNT_CONFIG:-${RUN_DIR}/configs/body-count.yaml}"
RAW_COUNT_DIR="${ART_DIR}/raw-count"
RAW_RATIO_DIR="${ART_DIR}/raw-ratio"
BODY_COUNT_DIR="${ART_DIR}/body-count"
BODY_RATIO_DIR="${ART_DIR}/body-ratio"

rm -rf "${ART_DIR}"
mkdir -p "$ART_DIR"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${ART_DIR}" "006-salamander-aliked-body-score-ablation"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

run_variant() {
  local config_path="$1"
  local output_dir="$2"

  uv run python -u -m animalclef_pipeline run \
    --config "${config_path}" \
    --output-dir "${output_dir}" \
    2>&1 | tee -a "$LOG_PATH"

  uv run python "${BASELINE_COMPARE_SCRIPT}" \
    --baseline-dir "${BASELINE_DIR}" \
    --candidate-dir "${output_dir}" \
    --dataset SalamanderID2025 \
    2>&1 | tee -a "$LOG_PATH"

  uv run python -u -m animalclef_pipeline pair-bench \
    --config "${config_path}" \
    --output-dir "${output_dir}/pair_benchmark" \
    2>&1 | tee -a "$LOG_PATH"
}

echo "=== raw-count ===" | tee "$LOG_PATH"
run_variant "${RAW_COUNT_CONFIG}" "${RAW_COUNT_DIR}"

echo "=== raw-ratio ===" | tee -a "$LOG_PATH"
run_variant "${RAW_RATIO_CONFIG}" "${RAW_RATIO_DIR}"

echo "=== body-count ===" | tee -a "$LOG_PATH"
run_variant "${BODY_COUNT_CONFIG}" "${BODY_COUNT_DIR}"

echo "=== body-ratio ===" | tee -a "$LOG_PATH"
run_variant "${BODY_RATIO_CONFIG}" "${BODY_RATIO_DIR}"

uv run python "${RUN_DIR}/scripts/compare_aliked_body_score_variants.py" \
  --raw-count-dir "${RAW_COUNT_DIR}" \
  --raw-ratio-dir "${RAW_RATIO_DIR}" \
  --body-count-dir "${BODY_COUNT_DIR}" \
  --body-ratio-dir "${BODY_RATIO_DIR}" \
  --dataset SalamanderID2025 \
  2>&1 | tee -a "$LOG_PATH"

export STATUS_SUMMARY_PATH="${SUMMARY_PATH}"
export STATUS_JOB_LOG_PATH="${LOG_PATH}"
export STATUS_JOB_RUN_DIR="${RUN_DIR}"
export STATUS_JOB_ART_DIR="${ART_DIR}"
export STATUS_JOB_BASELINE_DIR="${BASELINE_DIR}"
export STATUS_JOB_RAW_COUNT_CONFIG="${RAW_COUNT_CONFIG}"
export STATUS_JOB_RAW_RATIO_CONFIG="${RAW_RATIO_CONFIG}"
export STATUS_JOB_BODY_COUNT_CONFIG="${BODY_COUNT_CONFIG}"
export STATUS_JOB_BODY_RATIO_CONFIG="${BODY_RATIO_CONFIG}"
export STATUS_JOB_RAW_COUNT_DIR="${RAW_COUNT_DIR}"
export STATUS_JOB_RAW_RATIO_DIR="${RAW_RATIO_DIR}"
export STATUS_JOB_BODY_COUNT_DIR="${BODY_COUNT_DIR}"
export STATUS_JOB_BODY_RATIO_DIR="${BODY_RATIO_DIR}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path


summary = {
    "schema_version": 1,
    "job_type": "variant_sweep",
    "experiment_name": "006-salamander-aliked-body-score-ablation",
    "dataset": "SalamanderID2025",
    "run_dir": os.environ["STATUS_JOB_RUN_DIR"],
    "artifacts_dir": os.environ["STATUS_JOB_ART_DIR"],
    "log_path": os.environ["STATUS_JOB_LOG_PATH"],
    "baseline_dir": os.environ["STATUS_JOB_BASELINE_DIR"],
    "configs": {
        "raw_count": os.environ["STATUS_JOB_RAW_COUNT_CONFIG"],
        "raw_ratio": os.environ["STATUS_JOB_RAW_RATIO_CONFIG"],
        "body_count": os.environ["STATUS_JOB_BODY_COUNT_CONFIG"],
        "body_ratio": os.environ["STATUS_JOB_BODY_RATIO_CONFIG"],
    },
    "variant_run_dirs": {
        "raw_count": os.environ["STATUS_JOB_RAW_COUNT_DIR"],
        "raw_ratio": os.environ["STATUS_JOB_RAW_RATIO_DIR"],
        "body_count": os.environ["STATUS_JOB_BODY_COUNT_DIR"],
        "body_ratio": os.environ["STATUS_JOB_BODY_RATIO_DIR"],
    },
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
}
Path(os.environ["STATUS_SUMMARY_PATH"]).write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8",
)
PY

ac_status_python job-final \
  --output-dir "${ART_DIR}" \
  --experiment-name "006-salamander-aliked-body-score-ablation" \
  --state "succeeded" \
  --summary-path "${SUMMARY_PATH}" \
  --selected-datasets SalamanderID2025 \
  --message "Salamander ALIKED body-score ablation completed successfully." \
  --no-expect-submission \
  --no-expect-registry
