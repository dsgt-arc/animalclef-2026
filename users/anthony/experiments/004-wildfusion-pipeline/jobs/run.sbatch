#!/bin/bash
#SBATCH --job-name=wf-run
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t240 -qembers
#SBATCH --output=logs/run-%j.out

# Usage:
#   sbatch jobs/run.sbatch
#
# Runs the full WildFusion clustering pipeline on AnimalCLEF2026 data.

set -eu

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: WildFusion Clustering Pipeline"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
ARTIFACTS_DIR="artifacts"

# Model caches on scratch (not home)
export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

echo "Data dir: $DATA_DIR"
echo "Artifacts: $ARTIFACTS_DIR"
echo "HF cache: $HF_HOME"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync
echo ""

# Run pipeline
echo "=== Running WildFusion Pipeline ==="
uv run wf-run "$DATA_DIR" --output "$ARTIFACTS_DIR"

echo ""
echo "=== Pipeline Complete ==="
date

echo ""
echo "Outputs:"
ls -lh "$ARTIFACTS_DIR"/submission.csv 2>/dev/null || echo "  (no submission.csv found)"
ls -lh "$ARTIFACTS_DIR"/*_similarity.npy 2>/dev/null || echo "  (no similarity matrices found)"
