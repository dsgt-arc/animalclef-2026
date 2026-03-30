#!/bin/bash
#SBATCH --job-name=lizard-sweep
#SBATCH --output=logs/sweep-%j.out
#SBATCH --error=logs/sweep-%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=paceship-clef2026_animalclef

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

uv sync
uv run python scripts/evaluate_annotations.py \
    --annotations artifacts/annotation/annotations.json \
    --sweep \
    --image-dir ~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test \
    --mask-dir artifacts/masks
