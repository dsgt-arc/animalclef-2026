#!/bin/bash
#SBATCH --job-name=lizard-detect
#SBATCH --output=logs/detect-%j.out
#SBATCH --error=logs/detect-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

uv sync
uv run lizard-scales run --debug "$@"
