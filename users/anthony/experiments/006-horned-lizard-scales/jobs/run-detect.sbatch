#!/bin/bash
#SBATCH --job-name=lizard-detect
#SBATCH --output=logs/detect-%j.out
#SBATCH --error=logs/detect-%j.err
#SBATCH --time=02:00:00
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
uv run lizard-scales run --debug "$@"
