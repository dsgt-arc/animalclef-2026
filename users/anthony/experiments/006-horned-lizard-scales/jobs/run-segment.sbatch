#!/bin/bash
#SBATCH --job-name=lizard-segment
#SBATCH --output=logs/segment-%j.out
#SBATCH --error=logs/segment-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --account=paceship-dsgt_clef2026

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

uv sync --extra sam
uv run lizard-scales segment "$@"
