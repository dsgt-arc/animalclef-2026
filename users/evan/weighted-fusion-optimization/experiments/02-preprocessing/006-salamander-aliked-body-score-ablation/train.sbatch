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

RUN_DIR="experiments/02-preprocessing/006-salamander-aliked-body-score-ablation"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
LOG_PATH="${ART_DIR}/run-${SLURM_JOB_ID:-local}.log"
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

rm -rf "${ART_DIR}" "${RUN_DIR}/experiment_registry.jsonl"
mkdir -p "$ART_DIR"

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
