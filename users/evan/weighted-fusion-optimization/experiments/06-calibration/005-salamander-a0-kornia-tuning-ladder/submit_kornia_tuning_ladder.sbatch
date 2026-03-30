#!/bin/bash
#SBATCH -J ac26-sal24-launch
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/slurm-launch-%j.err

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

RUN_DIR="experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder"
PHASE="${PHASE:-disk_lg_budget}"
CONFIG_NAMES_CSV="${CONFIG_NAMES_CSV:-}"
RUNNER_KIND="${RUNNER_KIND:-run}"
KORNIA_MAX_KP_CSV="${KORNIA_MAX_KP_CSV:-1024,1536,2048}"
LOCAL_RESIZE_LONG_EDGE_CSV="${LOCAL_RESIZE_LONG_EDGE_CSV:-320,352,384}"
SHORTLIST_B_CSV="${SHORTLIST_B_CSV:-200,250,300}"
GATING_MODES_CSV="${GATING_MODES_CSV:-off,on}"
GATING_LOW="${GATING_LOW:-0.15}"
GATING_HIGH="${GATING_HIGH:-0.85}"
ANCHOR_KORNIA_MAX_KP="${ANCHOR_KORNIA_MAX_KP:-2048}"
ANCHOR_LOCAL_RESIZE_LONG_EDGE="${ANCHOR_LOCAL_RESIZE_LONG_EDGE:-384}"
CALIBRATION_METHOD="${CALIBRATION_METHOD:-platt}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-005-sal24}"
SAVE_DIR_ROOT="${SAVE_DIR_ROOT:-${RUN_DIR}/artifacts/runs}"
DRY_RUN="${DRY_RUN:-0}"

case "${RUNNER_KIND}" in
  run)
    RUNNER_SCRIPT="experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch"
    ;;
  cross_val)
    RUNNER_SCRIPT="experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch"
    ;;
  *)
    echo "Unsupported RUNNER_KIND: ${RUNNER_KIND}" >&2
    exit 1
    ;;
esac

ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts/launches/${PHASE}-${RUNNER_KIND}}"
GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR:-${ART_DIR}/generated_configs}"
SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"
SUBMITTED_JOBS_FILE="${SUBMITTED_JOBS_FILE:-${ART_DIR}/submitted_jobs.tsv}"
LAUNCH_MANIFEST_PATH="${LAUNCH_MANIFEST_PATH:-${ART_DIR}/launch_manifest.json}"
export RUN_DIR PHASE CONFIG_NAMES_CSV RUNNER_KIND RUNNER_SCRIPT KORNIA_MAX_KP_CSV
export LOCAL_RESIZE_LONG_EDGE_CSV SHORTLIST_B_CSV GATING_MODES_CSV GATING_LOW GATING_HIGH
export ANCHOR_KORNIA_MAX_KP ANCHOR_LOCAL_RESIZE_LONG_EDGE CALIBRATION_METHOD EXPERIMENT_PREFIX
export SAVE_DIR_ROOT DRY_RUN ART_DIR GENERATED_CONFIG_DIR SELECTED_VARIANTS_FILE
export SUBMITTED_JOBS_FILE LAUNCH_MANIFEST_PATH

mkdir -p "${ART_DIR}"

uv run --no-sync python "${RUN_DIR}/scripts/materialize_kornia_tuning_ladder.py" \
  --output-dir "${GENERATED_CONFIG_DIR}" \
  --phase "${PHASE}" \
  --kornia-max-kp-csv "${KORNIA_MAX_KP_CSV}" \
  --local-resize-long-edge-csv "${LOCAL_RESIZE_LONG_EDGE_CSV}" \
  --shortlist-b-csv "${SHORTLIST_B_CSV}" \
  --gating-modes-csv "${GATING_MODES_CSV}" \
  --gating-low "${GATING_LOW}" \
  --gating-high "${GATING_HIGH}" \
  --anchor-kornia-max-kp "${ANCHOR_KORNIA_MAX_KP}" \
  --anchor-local-resize-long-edge "${ANCHOR_LOCAL_RESIZE_LONG_EDGE}" \
  --calibration-method "${CALIBRATION_METHOD}" \
  --experiment-prefix "${EXPERIMENT_PREFIX}" \
  --save-dir-root "${SAVE_DIR_ROOT}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

manifest_path = Path(os.environ["GENERATED_CONFIG_DIR"]) / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
requested = [name.strip() for name in os.environ.get("CONFIG_NAMES_CSV", "").split(",") if name.strip()]
variants = manifest["variants"]
variants_by_name = {variant["run_name"]: variant for variant in variants}

if requested:
    missing = [name for name in requested if name not in variants_by_name]
    if missing:
        available = sorted(variants_by_name)
        raise SystemExit(
            f"Unknown CONFIG_NAMES_CSV entries: {missing}. Available run names: {available}"
        )
    selected = [variants_by_name[name] for name in requested]
else:
    selected = variants

selected_variants_path = Path(os.environ["SELECTED_VARIANTS_FILE"])
selected_variants_path.parent.mkdir(parents=True, exist_ok=True)
selected_variants_path.write_text(
    "".join(
        f"{variant['run_name']}\t{variant['config_path']}\t{variant['output_dir']}\n"
        for variant in selected
    ),
    encoding="utf-8",
)

launch_manifest = {
    "schema_version": 1,
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "phase": os.environ["PHASE"],
    "runner_kind_effective": os.environ["RUNNER_KIND"],
    "runner_script": os.environ["RUNNER_SCRIPT"],
    "dry_run": bool(int(os.environ["DRY_RUN"])),
    "artifacts_dir": os.environ["ART_DIR"],
    "generated_config_dir": os.environ["GENERATED_CONFIG_DIR"],
    "selected_variants_file": os.environ["SELECTED_VARIANTS_FILE"],
    "submitted_jobs_file": os.environ["SUBMITTED_JOBS_FILE"],
    "config_names_requested": requested,
    "kornia_max_kp_csv": os.environ["KORNIA_MAX_KP_CSV"],
    "local_resize_long_edge_csv": os.environ["LOCAL_RESIZE_LONG_EDGE_CSV"],
    "shortlist_b_csv": os.environ["SHORTLIST_B_CSV"],
    "gating_modes_csv": os.environ["GATING_MODES_CSV"],
    "gating_low": os.environ["GATING_LOW"],
    "gating_high": os.environ["GATING_HIGH"],
    "anchor_kornia_max_kp": os.environ["ANCHOR_KORNIA_MAX_KP"],
    "anchor_local_resize_long_edge": os.environ["ANCHOR_LOCAL_RESIZE_LONG_EDGE"],
    "calibration_method": os.environ["CALIBRATION_METHOD"],
    "selected_variants": selected,
}
Path(os.environ["LAUNCH_MANIFEST_PATH"]).write_text(
    json.dumps(launch_manifest, indent=2) + "\n",
    encoding="utf-8",
)
PY

readarray -t VARIANT_ROWS < "${SELECTED_VARIANTS_FILE}"
N_VARIANTS="${#VARIANT_ROWS[@]}"
if (( N_VARIANTS == 0 )); then
  echo "No variants selected for submission." >&2
  exit 1
fi

: > "${SUBMITTED_JOBS_FILE}"
for row in "${VARIANT_ROWS[@]}"; do
  IFS=$'\t' read -r RUN_NAME CONFIG_PATH VARIANT_OUTPUT_DIR <<< "${row}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    JOB_ID="dry-run"
    echo "DRY RUN: sbatch --export=ALL,CONFIG_PATH=${CONFIG_PATH},RUN_NAME=${RUN_NAME},RUN_DIR=${VARIANT_OUTPUT_DIR} ${RUNNER_SCRIPT}"
  else
    JOB_ID="$(sbatch --parsable \
      --export=ALL,CONFIG_PATH="${CONFIG_PATH}",RUN_NAME="${RUN_NAME}",RUN_DIR="${VARIANT_OUTPUT_DIR}" \
      "${RUNNER_SCRIPT}")"
    echo "Submitted ${RUN_NAME}: ${JOB_ID}"
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "${JOB_ID}" "${RUN_NAME}" "${CONFIG_PATH}" "${VARIANT_OUTPUT_DIR}" "${RUNNER_SCRIPT}" >> "${SUBMITTED_JOBS_FILE}"
done

python3 - <<'PY'
import json
import os
from pathlib import Path

manifest_path = Path(os.environ["LAUNCH_MANIFEST_PATH"])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
submitted_jobs = []
submitted_jobs_path = Path(os.environ["SUBMITTED_JOBS_FILE"])
for line in submitted_jobs_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    job_id, run_name, config_path, output_dir, runner_script = line.split("\t")
    submitted_jobs.append(
        {
            "job_id": job_id,
            "run_name": run_name,
            "config_path": config_path,
            "output_dir": output_dir,
            "runner_script": runner_script,
        }
    )
manifest["submitted_jobs"] = submitted_jobs
manifest["selected_variant_count"] = len(manifest["selected_variants"])
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

echo "Phase: ${PHASE}"
echo "Runner kind: ${RUNNER_KIND}"
echo "Selected variants: ${N_VARIANTS}"
echo "Launch manifest: ${LAUNCH_MANIFEST_PATH}"
