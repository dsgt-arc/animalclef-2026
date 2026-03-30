#!/bin/bash
#SBATCH -J ac26-sal7-cv
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 48:00:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/slurm-cv-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/slurm-cv-%j.err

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

RUN_DIR="experiments/02-preprocessing/007-salamander-squarepad-local-ari-search"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
CV_ROOT="${CV_ROOT:-${ART_DIR}/cross_val}"
LOG_PATH="${CV_ROOT}/run-${SLURM_JOB_ID:-local}.log"
DATASET="${DATASET:-SalamanderID2025}"
FOLDS="${FOLDS:-0,1,2,3,4}"
MANIFEST_PATH="${CV_ROOT}/job_manifest.json"
COMPARISON_JSON="${CV_ROOT}/comparison_squarepad_local_cv_variants.json"
COMPARISON_MD="${CV_ROOT}/comparison_squarepad_local_cv_variants.md"

mkdir -p "${CV_ROOT}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${CV_ROOT}" "007-salamander-squarepad-local-ari-search-cv"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

if [[ -n "${CONFIG_NAMES_CSV:-}" ]]; then
  IFS=',' read -r -a CONFIG_NAMES <<< "${CONFIG_NAMES_CSV}"
else
  CONFIG_NAMES=(
    "squarepad-control-2ch"
    "squarepad-body-aliked-ratio"
    "squarepad-raw-aliked-ratio"
  )
fi

EXPECTED_CONFIG_NAMES=(
  "squarepad-control-2ch"
  "squarepad-body-aliked-ratio"
  "squarepad-raw-aliked-ratio"
)

if (( ${#CONFIG_NAMES[@]} < 1 )); then
  echo "No confirmation configs selected." >&2
  exit 1
fi

run_cv_variant() {
  local config_key="$1"
  local config_path="${RUN_DIR}/configs/${config_key}.yaml"
  local output_dir="${CV_ROOT}/${config_key}"

  if [[ ! -f "${config_path}" ]]; then
    echo "Missing config: ${config_path}" >&2
    exit 1
  fi

  rm -rf "${output_dir}"
  echo "=== ${config_key} ===" | tee -a "${LOG_PATH}"

  uv run python -u -m animalclef_pipeline cross-val \
    --config "${config_path}" \
    --output-dir "${output_dir}" \
    --folds "${FOLDS}" \
    2>&1 | tee -a "${LOG_PATH}"
}

: > "${LOG_PATH}"
for config_key in "${CONFIG_NAMES[@]}"; do
  run_cv_variant "${config_key}"
done

COMPARE_ARGS=()
for config_key in "${CONFIG_NAMES[@]}"; do
  if [[ ! -f "${CV_ROOT}/${config_key}/cv_summary.json" ]]; then
    echo "Missing CV summary for ${config_key}" >&2
    exit 1
  fi
  COMPARE_ARGS+=(--variant "${config_key}=${CV_ROOT}/${config_key}")
done

uv run python "${RUN_DIR}/scripts/compare_cv_variants.py" \
  "${COMPARE_ARGS[@]}" \
  --dataset "${DATASET}" \
  --output-json "${COMPARISON_JSON}" \
  --output-md "${COMPARISON_MD}" \
  2>&1 | tee -a "${LOG_PATH}"

STATUS_CONFIG_NAMES_CSV="$(IFS=,; printf '%s' "${CONFIG_NAMES[*]}")"
STATUS_EXPECTED_CONFIG_NAMES_CSV="$(IFS=,; printf '%s' "${EXPECTED_CONFIG_NAMES[*]}")"
STATUS_VARIANT_OVERRIDE=0
if [[ "${STATUS_CONFIG_NAMES_CSV}" != "${STATUS_EXPECTED_CONFIG_NAMES_CSV}" ]]; then
  STATUS_VARIANT_OVERRIDE=1
fi

export STATUS_MANIFEST_PATH="${MANIFEST_PATH}"
export STATUS_JOB_DATASET="${DATASET}"
export STATUS_JOB_LOG_PATH="${LOG_PATH}"
export STATUS_JOB_RUN_DIR="${RUN_DIR}"
export STATUS_JOB_ART_DIR="${ART_DIR}"
export STATUS_JOB_CV_ROOT="${CV_ROOT}"
export STATUS_JOB_COMPARISON_JSON="${COMPARISON_JSON}"
export STATUS_JOB_COMPARISON_MD="${COMPARISON_MD}"
export STATUS_JOB_CONFIG_NAMES_CSV="${STATUS_CONFIG_NAMES_CSV}"
export STATUS_JOB_EXPECTED_CONFIG_NAMES_CSV="${STATUS_EXPECTED_CONFIG_NAMES_CSV}"
export STATUS_JOB_FOLDS="${FOLDS}"
export STATUS_JOB_VARIANT_OVERRIDE="${STATUS_VARIANT_OVERRIDE}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _split_csv(raw: str) -> list[str]:
    return [item for item in raw.split(",") if item]


manifest_path = Path(os.environ["STATUS_MANIFEST_PATH"])
selected_variants = _split_csv(os.environ.get("STATUS_JOB_CONFIG_NAMES_CSV", ""))
expected_variants = _split_csv(os.environ.get("STATUS_JOB_EXPECTED_CONFIG_NAMES_CSV", ""))
cv_root = Path(os.environ["STATUS_JOB_CV_ROOT"])
report = {
    "schema_version": 1,
    "job_type": "cross_val_confirmation",
    "experiment_name": "007-salamander-squarepad-local-ari-search",
    "dataset": os.environ["STATUS_JOB_DATASET"],
    "run_dir": os.environ["STATUS_JOB_RUN_DIR"],
    "artifacts_dir": os.environ["STATUS_JOB_ART_DIR"],
    "cross_val_dir": str(cv_root),
    "log_path": os.environ["STATUS_JOB_LOG_PATH"],
    "comparison_json": os.environ["STATUS_JOB_COMPARISON_JSON"],
    "comparison_md": os.environ["STATUS_JOB_COMPARISON_MD"],
    "selected_variants": selected_variants,
    "expected_variants": expected_variants,
    "selected_folds": _split_csv(os.environ.get("STATUS_JOB_FOLDS", "")),
    "variant_override": os.environ.get("STATUS_JOB_VARIANT_OVERRIDE") == "1",
    "variant_cv_dirs": {name: str(cv_root / name) for name in selected_variants},
    "variant_cv_summaries": {name: str(cv_root / name / "cv_summary.json") for name in selected_variants},
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
}
manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY

FINAL_STATUS_ARGS=(
  job-final
  --output-dir "${CV_ROOT}"
  --experiment-name "007-salamander-squarepad-local-ari-search-cv"
  --state "succeeded"
  --summary-path "${MANIFEST_PATH}"
  --selected-datasets "${DATASET}"
  --message "Square-pad SAL-01 outer-fold confirmation completed successfully."
  --no-expect-submission
  --no-expect-registry
)

if [[ "${STATUS_VARIANT_OVERRIDE}" == "1" ]]; then
  FINAL_STATUS_ARGS+=(--suspicious-signal "selected_variants_override")
fi

ac_status_python "${FINAL_STATUS_ARGS[@]}"
