#!/bin/bash
#SBATCH -J ac26-sal25-launch
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/slurm-launch-%j.err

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

RUN_DIR="experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness"
CONFIGS=(
  "${RUN_DIR}/configs/agglo-powell-control.yaml"
  "${RUN_DIR}/configs/agglo-random-dirichlet-default.yaml"
  "${RUN_DIR}/configs/agglo-random-dirichlet-1024-sparse.yaml"
)
ART_DIR="${RUN_DIR}/artifacts/launches/default"
SUBMITTED_JOBS_FILE="${ART_DIR}/submitted_jobs.tsv"
LAUNCH_MANIFEST_PATH="${ART_DIR}/launch_manifest.json"
RUNNER_SCRIPT="experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch"

mkdir -p "${ART_DIR}"
: > "${SUBMITTED_JOBS_FILE}"

python3 - <<'PY'
import json
from datetime import datetime, timezone
from pathlib import Path

art_dir = Path("experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/artifacts/launches/default")
manifest = {
    "schema_version": 1,
    "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "experiment_path": "experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness",
    "runner_script": "experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch",
    "configs": [
        "experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/configs/agglo-powell-control.yaml",
        "experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/configs/agglo-random-dirichlet-default.yaml",
        "experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/configs/agglo-random-dirichlet-1024-sparse.yaml",
    ],
}
(art_dir / "launch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

for CONFIG_PATH in "${CONFIGS[@]}"; do
  readarray -t META < <(python3 - <<'PY' "${CONFIG_PATH}"
import sys
from pathlib import Path
import yaml

path = Path(sys.argv[1])
data = yaml.safe_load(path.read_text(encoding="utf-8"))
print(str(path.resolve()))
print(data["experiment"]["name"])
print(data["logging"]["save_dir"])
PY
)
  CONFIG_ABS_PATH="${META[0]}"
  RUN_NAME="${META[1]}"
  VARIANT_OUTPUT_DIR="${META[2]}"
  JOB_ID="$(sbatch --parsable \
    --export=ALL,CONFIG_PATH="${CONFIG_ABS_PATH}",RUN_NAME="${RUN_NAME}",RUN_DIR="${VARIANT_OUTPUT_DIR}" \
    "${RUNNER_SCRIPT}")"
  printf '%s\t%s\t%s\t%s\t%s\n' "${JOB_ID}" "${RUN_NAME}" "${CONFIG_ABS_PATH}" "${VARIANT_OUTPUT_DIR}" "${RUNNER_SCRIPT}" >> "${SUBMITTED_JOBS_FILE}"
  echo "Submitted ${RUN_NAME}: ${JOB_ID}"
done

python3 - <<'PY'
import json
from pathlib import Path

manifest_path = Path("experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/artifacts/launches/default/launch_manifest.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
submitted_jobs = []
submitted_jobs_path = Path("experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness/artifacts/launches/default/submitted_jobs.tsv")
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
