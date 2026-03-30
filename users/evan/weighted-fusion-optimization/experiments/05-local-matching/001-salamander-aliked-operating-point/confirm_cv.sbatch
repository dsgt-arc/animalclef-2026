#!/bin/bash
#SBATCH -J ac26-sal8op-cv-launch
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/slurm-cv-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/slurm-cv-launch-%j.err

set -euxo pipefail

# Usage:
#   CONFIG_NAMES_CSV='le384-kp1024,le448-kp1536' MAX_PARALLEL_VARIANTS=2 sbatch confirm_cv.sbatch
#   CONFIG_NAMES_CSV='le384-kp1024,le448-kp1536,le448-kp2048,le448-kp3072' \
#   MATERIALIZE_LOCAL_MAX_KPS_CSV='768,1024,1536,2048,3072' \
#   MAX_PARALLEL_VARIANTS=2 sbatch confirm_cv.sbatch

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

RUN_DIR="experiments/05-local-matching/001-salamander-aliked-operating-point"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
CV_ROOT="${CV_ROOT:-${ART_DIR}/cross_val}"
GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR:-${CV_ROOT}/generated_configs}"
DATASET="${DATASET:-SalamanderID2025}"
BASE_CONFIG="${BASE_CONFIG:-${RUN_DIR}/config.yaml}"
FOLDS="${FOLDS:-0,1,2,3,4}"
MAX_PARALLEL_VARIANTS="${MAX_PARALLEL_VARIANTS:-3}"
MATERIALIZE_LOCAL_RESIZE_LONG_EDGES_CSV="${MATERIALIZE_LOCAL_RESIZE_LONG_EDGES_CSV:-320,384,448,512}"
MATERIALIZE_LOCAL_MAX_KPS_CSV="${MATERIALIZE_LOCAL_MAX_KPS_CSV:-768,1024,1536}"
SELECTED_VARIANTS_FILE="${CV_ROOT}/selected_variants.txt"
LAUNCH_MANIFEST_PATH="${CV_ROOT}/launch_manifest.json"
export RUN_DIR ART_DIR CV_ROOT GENERATED_CONFIG_DIR DATASET BASE_CONFIG FOLDS MAX_PARALLEL_VARIANTS MATERIALIZE_LOCAL_RESIZE_LONG_EDGES_CSV MATERIALIZE_LOCAL_MAX_KPS_CSV SELECTED_VARIANTS_FILE LAUNCH_MANIFEST_PATH

if [[ ! -f "${BASE_CONFIG}" && -f "/mnt/beegfs/projects/esmit61/animalclef-2026/${BASE_CONFIG}" ]]; then
  BASE_CONFIG="/mnt/beegfs/projects/esmit61/animalclef-2026/${BASE_CONFIG}"
fi
if [[ ! -f "${BASE_CONFIG}" ]]; then
  echo "BASE_CONFIG does not exist: ${BASE_CONFIG}" >&2
  exit 1
fi

if [[ -z "${CONFIG_NAMES_CSV:-}" ]]; then
  echo "CONFIG_NAMES_CSV is required for SAL-08 CV confirmation, for example: le384-kp1024,le448-kp1536" >&2
  exit 1
fi

mkdir -p "${CV_ROOT}"

read -r -a MATERIALIZE_LOCAL_RESIZE_LONG_EDGES <<< "${MATERIALIZE_LOCAL_RESIZE_LONG_EDGES_CSV//,/ }"
read -r -a MATERIALIZE_LOCAL_MAX_KPS <<< "${MATERIALIZE_LOCAL_MAX_KPS_CSV//,/ }"

uv run python "${RUN_DIR}/scripts/materialize_phase_a_configs.py" \
  --base-config "${BASE_CONFIG}" \
  --output-dir "${GENERATED_CONFIG_DIR}" \
  --experiment-prefix "001-salamander-aliked-op" \
  --save-dir-root "${RUN_DIR}/artifacts/cross_val" \
  --local-resize-long-edges "${MATERIALIZE_LOCAL_RESIZE_LONG_EDGES[@]}" \
  --local-max-kps "${MATERIALIZE_LOCAL_MAX_KPS[@]}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

config_names = [name.strip() for name in os.environ["CONFIG_NAMES_CSV"].split(",") if name.strip()]
if not config_names:
    raise SystemExit("CONFIG_NAMES_CSV did not contain any variants.")

selected_variants_file = Path(os.environ["SELECTED_VARIANTS_FILE"])
selected_variants_file.parent.mkdir(parents=True, exist_ok=True)
selected_variants_file.write_text("".join(f"{name}\n" for name in config_names), encoding="utf-8")

manifest = {
    "schema_version": 1,
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "dataset": os.environ["DATASET"],
    "base_config": os.environ["BASE_CONFIG"],
    "folds": os.environ["FOLDS"],
    "cv_root": os.environ["CV_ROOT"],
    "generated_config_dir": os.environ["GENERATED_CONFIG_DIR"],
    "selected_variants": config_names,
    "max_parallel_variants_requested": int(os.environ["MAX_PARALLEL_VARIANTS"]),
    "materialized_local_resize_long_edges": [
        int(x.strip()) for x in os.environ["MATERIALIZE_LOCAL_RESIZE_LONG_EDGES_CSV"].split(",") if x.strip()
    ],
    "materialized_local_max_kps": [
        int(x.strip()) for x in os.environ["MATERIALIZE_LOCAL_MAX_KPS_CSV"].split(",") if x.strip()
    ],
}
Path(os.environ["LAUNCH_MANIFEST_PATH"]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

readarray -t CONFIG_NAMES < "${SELECTED_VARIANTS_FILE}"
N_VARIANTS="${#CONFIG_NAMES[@]}"
if (( N_VARIANTS == 0 )); then
  echo "No variants selected after parsing CONFIG_NAMES_CSV." >&2
  exit 1
fi

PARALLEL_LIMIT="${MAX_PARALLEL_VARIANTS}"
if (( PARALLEL_LIMIT < 1 )); then
  PARALLEL_LIMIT=1
fi
if (( PARALLEL_LIMIT > N_VARIANTS )); then
  PARALLEL_LIMIT="${N_VARIANTS}"
fi
ARRAY_SPEC="0-$((N_VARIANTS - 1))%${PARALLEL_LIMIT}"

ARRAY_JOB_ID="$(sbatch --parsable \
  --array="${ARRAY_SPEC}" \
  --export=ALL,RUN_DIR="${RUN_DIR}",ART_DIR="${ART_DIR}",CV_ROOT="${CV_ROOT}",GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR}",DATASET="${DATASET}",BASE_CONFIG="${BASE_CONFIG}",SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE}" \
  "${RUN_DIR}/confirm_cv_variant.sbatch")"

COMPARE_JOB_ID="$(sbatch --parsable \
  --dependency="afterok:${ARRAY_JOB_ID}" \
  --export=ALL,RUN_DIR="${RUN_DIR}",ART_DIR="${ART_DIR}",CV_ROOT="${CV_ROOT}",GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR}",DATASET="${DATASET}",BASE_CONFIG="${BASE_CONFIG}",SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE}" \
  "${RUN_DIR}/confirm_cv_compare.sbatch")"

export ARRAY_JOB_ID COMPARE_JOB_ID ARRAY_SPEC PARALLEL_LIMIT

python3 - <<'PY'
import json
import os
from pathlib import Path

manifest_path = Path(os.environ["LAUNCH_MANIFEST_PATH"])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["array_job_id"] = os.environ["ARRAY_JOB_ID"]
manifest["compare_job_id"] = os.environ["COMPARE_JOB_ID"]
manifest["array_spec"] = os.environ["ARRAY_SPEC"]
manifest["parallel_limit_effective"] = int(os.environ["PARALLEL_LIMIT"])
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

echo "Submitted CV variant array job: ${ARRAY_JOB_ID}"
echo "Submitted dependent compare job: ${COMPARE_JOB_ID}"
echo "Selected variants: ${CONFIG_NAMES_CSV}"
echo "Array spec: ${ARRAY_SPEC}"
