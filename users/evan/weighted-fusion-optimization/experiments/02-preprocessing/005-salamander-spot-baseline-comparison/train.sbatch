#!/bin/bash
#SBATCH -J ac26-spot-full
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -p b.q
#SBATCH -o experiments/02-preprocessing/005-salamander-spot-baseline-comparison/slurm-%j.out
#SBATCH -e experiments/02-preprocessing/005-salamander-spot-baseline-comparison/slurm-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export TMPDIR="/tmp/animalclef-${USER}-${SLURM_JOB_ID}"
  mkdir -p "$TMPDIR"
  export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
else
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
fi
export UV_LINK_MODE=copy
export HF_HOME=~/scratch/animalclef-2026/hf_cache
export TORCH_HOME=~/scratch/animalclef-2026/torch_cache
mkdir -p "$HF_HOME" "$TORCH_HOME"

RUN_DIR="experiments/02-preprocessing/005-salamander-spot-baseline-comparison"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
LOG_PATH="${ART_DIR}/run-${SLURM_JOB_ID:-local}.log"
BASELINE_DIR="experiments/01-baseline/001-baseline-megadescriptor/artifacts"
BODY_CONFIG="${BODY_CONFIG:-${RUN_DIR}/config.yaml}"
RAW_CONFIG="${RAW_CONFIG:-${RUN_DIR}/configs/raw-local-control.yaml}"
SPOT_CONFIG="${SPOT_CONFIG:-${RUN_DIR}/configs/spot-masked-local.yaml}"
RAW_DIR="${ART_DIR}/raw-local-control"
BODY_DIR="${ART_DIR}/body-masked-local"
SPOT_DIR="${ART_DIR}/spot-masked-local"
mkdir -p "$ART_DIR"

run_variant() {
  local config_path="$1"
  local output_dir="$2"

  uv run python -u -m animalclef_pipeline run \
    --config "${config_path}" \
    --output-dir "${output_dir}" \
    2>&1 | tee -a "$LOG_PATH"

  uv run python "${RUN_DIR}/scripts/compare_against_baseline.py" \
    --baseline-dir "${BASELINE_DIR}" \
    --candidate-dir "${output_dir}" \
    --dataset SalamanderID2025 \
    2>&1 | tee -a "$LOG_PATH"

  uv run python -u -m animalclef_pipeline pair-bench \
    --config "${config_path}" \
    --output-dir "${output_dir}/pair_benchmark" \
    2>&1 | tee -a "$LOG_PATH"
}

echo "=== raw local control ===" | tee "$LOG_PATH"
run_variant "${RAW_CONFIG}" "${RAW_DIR}"

echo "=== body-masked local ===" | tee -a "$LOG_PATH"
run_variant "${BODY_CONFIG}" "${BODY_DIR}"

echo "=== spot-masked local ===" | tee -a "$LOG_PATH"
run_variant "${SPOT_CONFIG}" "${SPOT_DIR}"

uv run python "${RUN_DIR}/scripts/compare_local_mask_variants.py" \
  --raw-dir "${RAW_DIR}" \
  --body-dir "${BODY_DIR}" \
  --spot-dir "${SPOT_DIR}" \
  --dataset SalamanderID2025 \
  2>&1 | tee -a "$LOG_PATH"

uv run python "${RUN_DIR}/scripts/visualize_run_diagnostics.py" \
  --baseline-dir "${RAW_DIR}" \
  --candidate-dir "${BODY_DIR}" \
  --dataset SalamanderID2025 \
  --output-dir "${ART_DIR}/body_vs_raw_visual_diagnostics" \
  2>&1 | tee -a "$LOG_PATH"

uv run python "${RUN_DIR}/scripts/visualize_run_diagnostics.py" \
  --baseline-dir "${RAW_DIR}" \
  --candidate-dir "${SPOT_DIR}" \
  --dataset SalamanderID2025 \
  --output-dir "${ART_DIR}/spot_vs_raw_visual_diagnostics" \
  2>&1 | tee -a "$LOG_PATH"

uv run python "${RUN_DIR}/scripts/visualize_matcher_alignment.py" \
  --config "${BODY_CONFIG}" \
  --dataset SalamanderID2025 \
  --split val \
  --indices 0,1,2,3 \
  --pair 0,1 \
  --device cuda \
  --cache-root "${BODY_DIR}/SalamanderID2025" \
  --output-dir "${BODY_DIR}/alignment_debug_val" \
  2>&1 | tee -a "$LOG_PATH"

uv run python "${RUN_DIR}/scripts/visualize_matcher_alignment.py" \
  --config "${SPOT_CONFIG}" \
  --dataset SalamanderID2025 \
  --split val \
  --indices 0,1,2,3 \
  --pair 0,1 \
  --device cuda \
  --cache-root "${SPOT_DIR}/SalamanderID2025" \
  --output-dir "${SPOT_DIR}/alignment_debug_val" \
  2>&1 | tee -a "$LOG_PATH"
