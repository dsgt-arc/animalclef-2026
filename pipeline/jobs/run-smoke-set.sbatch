#!/bin/bash
#SBATCH --job-name=animalclef-smoke-set
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t30 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# End-to-end smoke set: run the full Luigi merge target on a tiny subset.
#
# Usage:
#   sbatch jobs/run-smoke-set.sbatch [limit]
#
# This exercises the full smoke set under Luigi: all species submissions plus
# the final merge step, using a fresh per-job artifact_root under node-local
# TMPDIR. The run root is cleaned up on exit unless ARTIFACTS_DIR is explicitly
# overridden.

set -eu

LIMIT="${1:-20}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-smoke-set (limit=$LIMIT)"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.smoke.yaml)}"
LOCAL_JOB_ROOT="${TMPDIR}/${SLURM_JOB_ID}"
mkdir -p "$LOCAL_JOB_ROOT"

if [ -n "${ARTIFACTS_DIR:-}" ]; then
    ARTIFACTS_DIR=$(realpath -m "$ARTIFACTS_DIR")
else
    ARTIFACTS_DIR="$(mktemp -d "${LOCAL_JOB_ROOT}/pipeline-smoke-set.XXXXXX")"
fi

cleanup() {
    rm -rf "$LOCAL_JOB_ROOT"
}
trap cleanup EXIT INT TERM

export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
LOCAL_VENV="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_PROJECT_ENVIRONMENT="$LOCAL_VENV"
export UV_LINK_MODE=copy
mkdir -p "$(dirname "$LOCAL_VENV")"

module load cuda/12.6.1

echo "Limit:     $LIMIT"
echo "Data dir:  $DATA_DIR"
echo "Config:    $CONFIG_PATH"
echo "Artifacts: $ARTIFACTS_DIR"
echo "HF cache:  $HF_HOME"
echo "UV cache:  $UV_CACHE_DIR"
echo "Venv:      $UV_PROJECT_ENVIRONMENT"
echo "Cleanup:   local job root is removed on exit"
echo ""

echo "Installing venv onto local NVMe from cached wheels..."
time uv sync --extra gpu
echo ""

echo "=== Running smoke set via Luigi merge (limit=$LIMIT) ==="
# workers=1 keeps repeated model loads in the same process for this smoke set.
uv run animalclef merge \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --config "$CONFIG_PATH" \
    --workers 1 \
    --limit "$LIMIT"

echo ""
echo "=== Complete: smoke set (limit=$LIMIT) ==="
date

echo ""
if [ -f "$ARTIFACTS_DIR/submission.csv" ]; then
    echo "=== submission.csv (head) ==="
    head -20 "$ARTIFACTS_DIR/submission.csv"
    echo "..."
    wc -l "$ARTIFACTS_DIR/submission.csv"
else
    echo "No merged submission CSV was produced."
fi
