#!/bin/bash
#SBATCH --job-name=sr-evaluate
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=16G
#SBATCH -t 30 -q embers
#SBATCH --output=logs/evaluate-%j.out
#SBATCH --error=logs/evaluate-%j.err

set -eu

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

# Setup environment
scratch_dir=$(realpath ~/scratch/animalclef-2026)
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

DATA_DIR="${scratch_dir}/data/animal-clef-2026"

echo "Installing dependencies..."
uv sync

echo "Running evaluation..."
uv run python scripts/evaluate_sr.py "$DATA_DIR"

echo ""
echo "=== Results ==="
cat results.md

echo ""
echo "End: $(date)"
