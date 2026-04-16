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
# Writes to a separate artifact_root (pipeline-smoke/) so full-dataset
# artifacts at pipeline/ are not affected and stale smoke artifacts can be
# wiped freely.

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
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath -m ~/scratch/animalclef-2026/artifacts/pipeline-smoke)}"
mkdir -p "$ARTIFACTS_DIR"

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
echo "Artifacts: $ARTIFACTS_DIR"
echo "HF cache:  $HF_HOME"
echo "UV cache:  $UV_CACHE_DIR"
echo "Venv:      $UV_PROJECT_ENVIRONMENT"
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
    --workers 1 \
    --limit "$LIMIT"

echo ""
echo "=== Complete: $SPECIES (smoke, limit=$LIMIT) ==="
date

echo ""
echo "Outputs:"
ls -lhR "$ARTIFACTS_DIR/$SPECIES/" 2>/dev/null || echo "  (no artifacts found)"
echo ""
if [ -f "$ARTIFACTS_DIR/$SPECIES/submission/species_submission.csv" ]; then
    echo "=== species_submission.csv (head) ==="
    head -20 "$ARTIFACTS_DIR/$SPECIES/submission/species_submission.csv"
    echo "..."
    wc -l "$ARTIFACTS_DIR/$SPECIES/submission/species_submission.csv"
fi
