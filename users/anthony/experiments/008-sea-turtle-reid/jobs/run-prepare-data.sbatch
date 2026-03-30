#!/bin/bash
#SBATCH --job-name=turtle-prep
#SBATCH --output=logs/prepare-%A_%a.out
#SBATCH --error=logs/prepare-%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

# CPU-only job (no GPU needed for SAM-vit-base)
# Submit as array for parallelism:
#   sbatch --array=0-7 jobs/run-prepare-data.sbatch
# Or single job:
#   sbatch jobs/run-prepare-data.sbatch

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

# Array job support: SLURM_ARRAY_TASK_ID and SLURM_ARRAY_TASK_COUNT
SHARD=${SLURM_ARRAY_TASK_ID:-0}
NUM_SHARDS=${SLURM_ARRAY_TASK_COUNT:-1}

uv sync
uv run python scripts/prepare_magicpony_data.py \
    --shard "$SHARD" --num-shards "$NUM_SHARDS" \
    --device cpu \
    "$@"
