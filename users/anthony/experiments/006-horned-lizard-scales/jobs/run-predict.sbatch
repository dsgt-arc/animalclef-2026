#!/bin/bash
#SBATCH --job-name=lizard-pred
#SBATCH --output=logs/predict-%j.out
#SBATCH --error=logs/predict-%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

uv sync --extra train
uv run lizard-scales predict "$@"
