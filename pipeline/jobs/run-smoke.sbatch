#!/bin/bash
#SBATCH --job-name=animalclef-smoke
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t30 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# End-to-end smoke test: tiny subsample through the full DAG on one species.
#
# Usage:
#   sbatch jobs/run-smoke.sbatch <species> [limit]
#
# Writes to a fresh, per-job artifact_root under node-local TMPDIR so every
# run is a real Luigi end-to-end execution. The run root is cleaned up on
# exit unless ARTIFACTS_DIR is explicitly overridden.

set -eu

SPECIES="${1:?Usage: sbatch jobs/run-smoke.sbatch <species> [limit]}"
LIMIT="${2:-20}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-smoke — $SPECIES (limit=$LIMIT)"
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
    ARTIFACTS_DIR="$(mktemp -d "${LOCAL_JOB_ROOT}/pipeline-smoke-${SPECIES}.XXXXXX")"
fi

cleanup() {
    rm -rf "$LOCAL_JOB_ROOT"
}
trap cleanup EXIT INT TERM

export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

# uv sync installs wheels from the persistent scratch wheel cache into a
# fresh node-local venv on NVMe. This beats `cp -a` of the installed venv
# (33k files, ~6GB) because uv reads fewer/larger wheel archives from scratch
# and extracts to fast local I/O.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
LOCAL_VENV="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_PROJECT_ENVIRONMENT="$LOCAL_VENV"
export UV_LINK_MODE=copy
mkdir -p "$(dirname "$LOCAL_VENV")"

module load cuda/12.6.1

echo "Species:   $SPECIES"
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

echo "=== Running smoke pipeline: $SPECIES (limit=$LIMIT) ==="
# workers=1 keeps every ExtractGlobalFeatures task in the same process so the
# in-memory model cache (models._MODEL_CACHE) actually hits — miewid loads
# once, megadescriptor loads once, instead of 4x each.
uv run animalclef species "$SPECIES" \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --config "$CONFIG_PATH" \
    --workers 1 \
    --limit "$LIMIT"

echo ""
echo "=== Complete: $SPECIES (smoke, limit=$LIMIT) ==="
date

echo ""
if [ -f "$ARTIFACTS_DIR/$SPECIES/submission/species_submission.csv" ]; then
    echo "=== species_submission.csv (head) ==="
    head -20 "$ARTIFACTS_DIR/$SPECIES/submission/species_submission.csv"
    echo "..."
    wc -l "$ARTIFACTS_DIR/$SPECIES/submission/species_submission.csv"
else
    echo "No submission CSV was produced."
fi
