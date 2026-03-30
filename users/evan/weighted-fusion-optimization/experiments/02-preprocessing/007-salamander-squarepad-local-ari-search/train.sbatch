#!/bin/bash
#SBATCH -J ac26-sal7
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 16:00:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/slurm-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/slurm-%j.err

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
LOG_PATH="${ART_DIR}/run-${SLURM_JOB_ID:-local}.log"
DATASET="${DATASET:-SalamanderID2025}"
CLEAN_ARTIFACTS="${CLEAN_ARTIFACTS:-0}"
MANIFEST_PATH="${ART_DIR}/job_manifest.json"
COMPARISON_JSON="${ART_DIR}/comparison_squarepad_local_variants.json"
COMPARISON_MD="${ART_DIR}/comparison_squarepad_local_variants.md"

if [[ "${CLEAN_ARTIFACTS}" == "1" ]]; then
  rm -rf "${ART_DIR}"
fi
mkdir -p "${ART_DIR}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${ART_DIR}" "007-salamander-squarepad-local-ari-search"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

if [[ -n "${CONFIG_NAMES_CSV:-}" ]]; then
  IFS=',' read -r -a CONFIG_NAMES <<< "${CONFIG_NAMES_CSV}"
else
  CONFIG_NAMES=(
    "squarepad-control-2ch"
    "squarepad-body-2ch"
    "squarepad-raw-aliked-count"
    "squarepad-raw-aliked-ratio"
    "squarepad-body-aliked-count"
    "squarepad-body-aliked-ratio"
  )
fi

EXPECTED_CONFIG_NAMES=(
  "squarepad-control-2ch"
  "squarepad-body-2ch"
  "squarepad-raw-aliked-count"
  "squarepad-raw-aliked-ratio"
  "squarepad-body-aliked-count"
  "squarepad-body-aliked-ratio"
)

run_variant() {
  local config_key="$1"
  local config_path="${RUN_DIR}/configs/${config_key}.yaml"
  local output_dir="${ART_DIR}/${config_key}"

  if [[ ! -f "${config_path}" ]]; then
    echo "Missing config: ${config_path}" >&2
    exit 1
  fi

  rm -rf "${output_dir}"
  echo "=== ${config_key} ===" | tee -a "${LOG_PATH}"

  uv run python -u -m animalclef_pipeline run \
    --config "${config_path}" \
    --output-dir "${output_dir}" \
    2>&1 | tee -a "${LOG_PATH}"

  uv run python -u -m animalclef_pipeline pair-bench \
    --config "${config_path}" \
    --output-dir "${output_dir}/pair_benchmark" \
    2>&1 | tee -a "${LOG_PATH}"
}

: > "${LOG_PATH}"
for config_key in "${CONFIG_NAMES[@]}"; do
  run_variant "${config_key}"
done

RUN_COMPARE=1
if (( ${#CONFIG_NAMES[@]} != ${#EXPECTED_CONFIG_NAMES[@]} )); then
  RUN_COMPARE=0
fi
for expected_key in "${EXPECTED_CONFIG_NAMES[@]}"; do
  FOUND_EXPECTED=0
  for selected_key in "${CONFIG_NAMES[@]}"; do
    if [[ "${selected_key}" == "${expected_key}" ]]; then
      FOUND_EXPECTED=1
      break
    fi
  done
  if [[ "${FOUND_EXPECTED}" != "1" || ! -d "${ART_DIR}/${expected_key}" ]]; then
    RUN_COMPARE=0
    break
  fi
done

if [[ "${RUN_COMPARE}" == "1" ]]; then
  uv run python "${RUN_DIR}/scripts/compare_squarepad_local_variants.py" \
    --control-2ch-dir "${ART_DIR}/squarepad-control-2ch" \
    --body-2ch-dir "${ART_DIR}/squarepad-body-2ch" \
    --raw-aliked-count-dir "${ART_DIR}/squarepad-raw-aliked-count" \
    --raw-aliked-ratio-dir "${ART_DIR}/squarepad-raw-aliked-ratio" \
    --body-aliked-count-dir "${ART_DIR}/squarepad-body-aliked-count" \
    --body-aliked-ratio-dir "${ART_DIR}/squarepad-body-aliked-ratio" \
    --dataset "${DATASET}" \
    --output-json "${COMPARISON_JSON}" \
    --output-md "${COMPARISON_MD}" \
    2>&1 | tee -a "${LOG_PATH}"
else
  echo "Skipping aggregate comparison because this job did not execute the full six-variant discovery matrix." | tee -a "${LOG_PATH}"
fi

STATUS_CONFIG_NAMES_CSV="$(IFS=,; printf '%s' "${CONFIG_NAMES[*]}")"
STATUS_EXPECTED_CONFIG_NAMES_CSV="$(IFS=,; printf '%s' "${EXPECTED_CONFIG_NAMES[*]}")"
export STATUS_MANIFEST_PATH="${MANIFEST_PATH}"
export STATUS_JOB_DATASET="${DATASET}"
export STATUS_JOB_LOG_PATH="${LOG_PATH}"
export STATUS_JOB_REGISTRY_PATH="${ART_DIR}/experiment_registry.jsonl"
export STATUS_JOB_RUN_DIR="${RUN_DIR}"
export STATUS_JOB_ART_DIR="${ART_DIR}"
export STATUS_JOB_COMPARISON_JSON="${COMPARISON_JSON}"
export STATUS_JOB_COMPARISON_MD="${COMPARISON_MD}"
export STATUS_JOB_COMPARE_RAN="${RUN_COMPARE}"
export STATUS_JOB_CONFIG_NAMES_CSV="${STATUS_CONFIG_NAMES_CSV}"
export STATUS_JOB_EXPECTED_CONFIG_NAMES_CSV="${STATUS_EXPECTED_CONFIG_NAMES_CSV}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _split_csv(raw: str) -> list[str]:
    return [item for item in raw.split(",") if item]


manifest_path = Path(os.environ["STATUS_MANIFEST_PATH"])
art_dir = Path(os.environ["STATUS_JOB_ART_DIR"])
config_names = _split_csv(os.environ.get("STATUS_JOB_CONFIG_NAMES_CSV", ""))
expected_names = _split_csv(os.environ.get("STATUS_JOB_EXPECTED_CONFIG_NAMES_CSV", ""))
report = {
    "schema_version": 1,
    "job_type": "variant_sweep",
    "experiment_name": "007-salamander-squarepad-local-ari-search",
    "dataset": os.environ["STATUS_JOB_DATASET"],
    "run_dir": os.environ["STATUS_JOB_RUN_DIR"],
    "artifacts_dir": str(art_dir),
    "log_path": os.environ["STATUS_JOB_LOG_PATH"],
    "registry_path": os.environ["STATUS_JOB_REGISTRY_PATH"],
    "compare_ran": os.environ.get("STATUS_JOB_COMPARE_RAN") == "1",
    "comparison_json": os.environ["STATUS_JOB_COMPARISON_JSON"],
    "comparison_md": os.environ["STATUS_JOB_COMPARISON_MD"],
    "selected_variants": config_names,
    "expected_variants": expected_names,
    "variant_run_dirs": {name: str(art_dir / name) for name in config_names},
    "pair_benchmark_dirs": {name: str(art_dir / name / "pair_benchmark") for name in config_names},
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
}
manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY

FINAL_STATUS_ARGS=(
  job-final
  --output-dir "${ART_DIR}"
  --experiment-name "007-salamander-squarepad-local-ari-search"
  --state "succeeded"
  --summary-path "${MANIFEST_PATH}"
  --registry-path "${ART_DIR}/experiment_registry.jsonl"
  --selected-datasets "${DATASET}"
  --message "Square-pad local discovery sweep completed successfully."
  --no-expect-submission
)

if [[ "${RUN_COMPARE}" != "1" ]]; then
  FINAL_STATUS_ARGS+=(--suspicious-signal "aggregate_comparison_skipped")
fi

ac_status_python "${FINAL_STATUS_ARGS[@]}"
