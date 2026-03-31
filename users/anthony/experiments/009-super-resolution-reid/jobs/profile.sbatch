#!/bin/bash
#SBATCH --job-name=sr-profile
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=8G
#SBATCH -t 30 -q embers
#SBATCH --output=logs/profile-%j.out
#SBATCH --error=logs/profile-%j.err

set -eu

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs artifacts

# Setup environment
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)

echo "Data root: $DATA_DIR"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

echo "Installing dependencies..."
uv sync

echo "Running resolution profiling..."
uv run python scripts/profile_resolution.py "$DATA_DIR"

echo ""
echo "=== Summary ==="
cat artifacts/resolution-profile/summary.md

echo ""
echo "End: $(date)"
