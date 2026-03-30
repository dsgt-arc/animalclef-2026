#!/bin/bash
set -euo pipefail

REPO_ROOT="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization"
EXPERIMENT_DIR="experiments/10-species-specialized/004-salamander-proof-ladder"
MANIFEST_NAME="${1:-proof_ladder}"
MANIFEST_PATH="${EXPERIMENT_DIR}/manifests/${MANIFEST_NAME}.txt"
SBATCH_SCRIPT="${EXPERIMENT_DIR}/run_cross_val_config.sbatch"

cd "${REPO_ROOT}"

if [[ ! -f "${MANIFEST_PATH}" ]]; then
  echo "Unknown manifest: ${MANIFEST_NAME}" >&2
  echo "Expected one of: proof_ladder, full_audit" >&2
  exit 1
fi

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
  echo "Missing sbatch script: ${SBATCH_SCRIPT}" >&2
  exit 1
fi

previous_job_id=""
submitted=0

while IFS= read -r config_path || [[ -n "${config_path}" ]]; do
  [[ -z "${config_path}" ]] && continue
  [[ "${config_path}" == \#* ]] && continue

  if [[ ! -f "${config_path}" ]]; then
    echo "Config not found: ${config_path}" >&2
    exit 1
  fi

  run_name="$(basename "${config_path}" .yaml)"
  run_dir="${EXPERIMENT_DIR}/artifacts/${MANIFEST_NAME}/${run_name}"

  sbatch_args=(
    --parsable
    --job-name="ac26-${run_name}"
    --export="ALL,CONFIG_PATH=${config_path},RUN_NAME=${run_name},RUN_DIR=${run_dir}"
  )

  if [[ -n "${previous_job_id}" ]]; then
    sbatch_args+=(--dependency="afterok:${previous_job_id}")
  fi

  job_id="$(sbatch "${sbatch_args[@]}" "${SBATCH_SCRIPT}")"
  printf "%s\t%s\n" "${job_id}" "${run_name}"
  previous_job_id="${job_id}"
  submitted=$((submitted + 1))
done < "${MANIFEST_PATH}"

if (( submitted == 0 )); then
  echo "Manifest did not contain any runnable configs: ${MANIFEST_PATH}" >&2
  exit 1
fi

echo "Submitted ${submitted} Salamander grouped-CV jobs from ${MANIFEST_NAME}."
echo "Artifacts will land under ${EXPERIMENT_DIR}/artifacts/${MANIFEST_NAME}/"
