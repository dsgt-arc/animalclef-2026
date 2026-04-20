#!/bin/bash
#SBATCH --job-name=animalclef-threshold-sweep
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH -p cpu-medium
#SBATCH -t60 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# Evaluate clustering / attachment threshold candidates using a fixed dev root
# and cached scored_pairs.parquet artifacts.
#
# Usage:
#   sbatch --wait jobs/run-threshold-sweep.sbatch \
#       /path/to/candidates.jsonl \
#       /path/to/results.jsonl \
#       /path/to/summary.json \
#       /path/to/best-config.yaml

set -euo pipefail

CANDIDATES_PATH="${1:?first arg must be candidates.jsonl}"
RESULTS_PATH="${2:-}"
SUMMARY_PATH="${3:-}"
BEST_CONFIG_PATH="${4:-}"

PIPELINE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO_ROOT="$(cd "${PIPELINE_DIR}/.." && pwd)"
cd "$PIPELINE_DIR"
mkdir -p logs

DATA_DIR="${DATA_DIR:-$(realpath ~/scratch/animalclef-2026/data/devsets/principled-f0p08-s42)}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath ~/scratch/animalclef-2026/artifacts/prod-config-dev-2026-04-18)}"
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.yaml)}"
LEIDEN_SEEDS="${LEIDEN_SEEDS:-}"
PRIMARY_METRIC="${PRIMARY_METRIC:-ari_mean}"
RESULTS_PATH="${RESULTS_PATH:-$(realpath -m ../users/anthony/experiments/animalclef2026-tracking/threshold-sweeps/results.jsonl)}"
SUMMARY_PATH="${SUMMARY_PATH:-$(realpath -m ../users/anthony/experiments/animalclef2026-tracking/threshold-sweeps/latest-summary.json)}"
BEST_CONFIG_PATH="${BEST_CONFIG_PATH:-$(realpath -m ../users/anthony/experiments/animalclef2026-tracking/threshold-sweeps/latest-best.yaml)}"
mkdir -p "$(dirname "$RESULTS_PATH")" "$(dirname "$SUMMARY_PATH")" "$(dirname "$BEST_CONFIG_PATH")"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$(realpath ~/scratch/animalclef-2026/.venv-pipeline)}"
export UV_LINK_MODE=copy

if [ ! -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]; then
    echo "Scratch venv missing at ${UV_PROJECT_ENVIRONMENT}; bootstrapping..."
    uv sync
fi

echo "=============================================="
echo "Job: animalclef-threshold-sweep"
echo "=============================================="
echo "Candidates:   ${CANDIDATES_PATH}"
echo "Data dir:     ${DATA_DIR}"
echo "Artifacts:    ${ARTIFACTS_DIR}"
echo "Config:       ${CONFIG_PATH}"
echo "Results:      ${RESULTS_PATH}"
echo "Summary:      ${SUMMARY_PATH}"
echo "Best config:  ${BEST_CONFIG_PATH}"
echo "Primary:      ${PRIMARY_METRIC}"
echo "Leiden seeds: ${LEIDEN_SEEDS:-<single-seed default>}"
echo "Venv:         ${UV_PROJECT_ENVIRONMENT}"
echo "PWD:          $(pwd)"
echo "Host:         $(hostname)"
date

echo "=== Running cached threshold sweep ==="
CMD=(
    uv run --no-sync animalclef threshold-sweep
    --data-root "$DATA_DIR"
    --artifact-root "$ARTIFACTS_DIR"
    --config "$CONFIG_PATH"
    --candidates-jsonl "$CANDIDATES_PATH"
    --results-path "$RESULTS_PATH"
    --summary-path "$SUMMARY_PATH"
    --best-config-out "$BEST_CONFIG_PATH"
)
if [ -n "$LEIDEN_SEEDS" ]; then
    CMD+=(--leiden-seeds "$LEIDEN_SEEDS")
fi
if [ -n "$PRIMARY_METRIC" ]; then
    CMD+=(--primary-metric "$PRIMARY_METRIC")
fi
"${CMD[@]}"

echo ""
echo "=== Complete: animalclef-threshold-sweep ==="
date
