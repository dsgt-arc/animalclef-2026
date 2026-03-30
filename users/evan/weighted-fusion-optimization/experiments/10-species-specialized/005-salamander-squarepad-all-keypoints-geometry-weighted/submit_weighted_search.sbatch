#!/bin/bash
#SBATCH -J ac26-sal27-launch
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/slurm-launch-%j.err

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

RUN_DIR="experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted"
CONFIGS_DIR="${RUN_DIR}/configs"
CONFIG_NAMES_CSV="${CONFIG_NAMES_CSV:-}"
ART_DIR="${RUN_DIR}/artifacts/launches/default"
SELECTED_VARIANTS_FILE="${ART_DIR}/selected_variants.tsv"
SUBMITTED_JOBS_FILE="${ART_DIR}/submitted_jobs.tsv"
LAUNCH_MANIFEST_PATH="${ART_DIR}/launch_manifest.json"
RUNNER_SCRIPT="experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch"

mkdir -p "${ART_DIR}"

python3 - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import yaml

run_dir = Path("experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted")
configs_dir = run_dir / "configs"
requested = [name.strip() for name in os.environ.get("CONFIG_NAMES_CSV", "").split(",") if name.strip()]

variants = []
for path in sorted(configs_dir.glob("*.yaml")):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    variants.append(
        {
            "run_name": data["experiment"]["name"],
            "config_path": str(path.resolve()),
            "output_dir": data["logging"]["save_dir"],
        }
    )

variants_by_name = {variant["run_name"]: variant for variant in variants}
if requested:
    missing = [name for name in requested if name not in variants_by_name]
    if missing:
        raise SystemExit(f"Unknown CONFIG_NAMES_CSV entries: {missing}")
    selected = [variants_by_name[name] for name in requested]
else:
    selected = variants

selected_path = run_dir / "artifacts" / "launches" / "default" / "selected_variants.tsv"
selected_path.parent.mkdir(parents=True, exist_ok=True)
selected_path.write_text(
    "".join(
        f"{variant['run_name']}\t{variant['config_path']}\t{variant['output_dir']}\n"
        for variant in selected
    ),
    encoding="utf-8",
)

manifest = {
    "schema_version": 1,
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "experiment_path": str(run_dir),
    "runner_script": "experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch",
    "config_names_requested": requested,
    "selected_variants": selected,
}
(run_dir / "artifacts" / "launches" / "default" / "launch_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8",
)
PY

: > "${SUBMITTED_JOBS_FILE}"
readarray -t VARIANT_ROWS < "${SELECTED_VARIANTS_FILE}"
if (( ${#VARIANT_ROWS[@]} == 0 )); then
  echo "No variants selected." >&2
  exit 1
fi

for row in "${VARIANT_ROWS[@]}"; do
  IFS=$'\t' read -r RUN_NAME CONFIG_PATH VARIANT_OUTPUT_DIR <<< "${row}"
  JOB_ID="$(sbatch --parsable \
    --export=ALL,CONFIG_PATH="${CONFIG_PATH}",RUN_NAME="${RUN_NAME}",RUN_DIR="${VARIANT_OUTPUT_DIR}" \
    "${RUNNER_SCRIPT}")"
  printf '%s\t%s\t%s\t%s\t%s\n' "${JOB_ID}" "${RUN_NAME}" "${CONFIG_PATH}" "${VARIANT_OUTPUT_DIR}" "${RUNNER_SCRIPT}" >> "${SUBMITTED_JOBS_FILE}"
  echo "Submitted ${RUN_NAME}: ${JOB_ID}"
done

python3 - <<'PY'
import json
from pathlib import Path

manifest_path = Path("experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/launches/default/launch_manifest.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
submitted_jobs = []
submitted_jobs_path = Path("experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/launches/default/submitted_jobs.tsv")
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
manifest["selected_variant_count"] = len(submitted_jobs)
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

echo "Launch manifest: ${LAUNCH_MANIFEST_PATH}"
echo "Submitted jobs file: ${SUBMITTED_JOBS_FILE}"
