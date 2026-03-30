#!/bin/bash
#SBATCH -J ac26-mat01-launch
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/slurm-launch-%j.err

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

RUN_DIR="experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR:-${ART_DIR}/generated_configs}"
SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"
LAUNCH_MANIFEST_PATH="${LAUNCH_MANIFEST_PATH:-${ART_DIR}/launch_manifest.json}"
SPECIES_CSV="${SPECIES_CSV:-LynxID2025,SeaTurtleID2022,SalamanderID2025}"
STAGES_CSV="${STAGES_CSV:-fast}"
CHANNEL_NAMES_CSV="${CHANNEL_NAMES_CSV:-}"
MAX_PARALLEL_VARIANTS="${MAX_PARALLEL_VARIANTS:-3}"
export RUN_DIR ART_DIR GENERATED_CONFIG_DIR SELECTED_VARIANTS_FILE LAUNCH_MANIFEST_PATH
export SPECIES_CSV STAGES_CSV CHANNEL_NAMES_CSV MAX_PARALLEL_VARIANTS

mkdir -p "${ART_DIR}"

uv run python "${RUN_DIR}/scripts/materialize_pair_benchmark_configs.py" \
  --output-dir "${GENERATED_CONFIG_DIR}" \
  --species-csv "${SPECIES_CSV}" \
  --stages-csv "${STAGES_CSV}" \
  --channel-names-csv "${CHANNEL_NAMES_CSV}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

manifest_path = Path(os.environ["GENERATED_CONFIG_DIR"]) / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
rows = []
for variant in manifest["variants"]:
    rows.append(
        "\t".join(
            [
                variant["species_name"],
                variant["species_slug"],
                variant["stage"],
                variant["channel_name"],
                variant["config_path"],
                variant["output_dir"],
            ]
        )
    )

selected_variants_path = Path(os.environ["SELECTED_VARIANTS_FILE"])
selected_variants_path.parent.mkdir(parents=True, exist_ok=True)
selected_variants_path.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")

launch_manifest = {
    "schema_version": 1,
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "artifacts_dir": os.environ["ART_DIR"],
    "generated_config_dir": os.environ["GENERATED_CONFIG_DIR"],
    "selected_variants_file": os.environ["SELECTED_VARIANTS_FILE"],
    "species_csv": os.environ["SPECIES_CSV"],
    "stages_csv": os.environ["STAGES_CSV"],
    "channel_names_csv": os.environ["CHANNEL_NAMES_CSV"],
    "variants": manifest["variants"],
    "max_parallel_variants_requested": int(os.environ["MAX_PARALLEL_VARIANTS"]),
}
Path(os.environ["LAUNCH_MANIFEST_PATH"]).write_text(
    json.dumps(launch_manifest, indent=2) + "\n",
    encoding="utf-8",
)
PY

readarray -t VARIANT_ROWS < "${SELECTED_VARIANTS_FILE}"
N_VARIANTS="${#VARIANT_ROWS[@]}"
if (( N_VARIANTS == 0 )); then
  echo "No MAT-01 variants selected." >&2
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
  --export=ALL,RUN_DIR="${RUN_DIR}",ART_DIR="${ART_DIR}",GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR}",SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE}" \
  "${RUN_DIR}/train_variant.sbatch")"

COMPARE_JOB_ID="$(sbatch --parsable \
  --dependency="afterok:${ARRAY_JOB_ID}" \
  --export=ALL,RUN_DIR="${RUN_DIR}",ART_DIR="${ART_DIR}",SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE}" \
  "${RUN_DIR}/train_compare.sbatch")"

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

echo "Submitted MAT-01 array job: ${ARRAY_JOB_ID}"
echo "Submitted MAT-01 compare job: ${COMPARE_JOB_ID}"
echo "Variant count: ${N_VARIANTS}"
echo "Array spec: ${ARRAY_SPEC}"
