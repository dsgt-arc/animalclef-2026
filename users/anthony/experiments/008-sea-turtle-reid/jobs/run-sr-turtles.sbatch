#!/bin/bash
#SBATCH --job-name=turtle-sr
#SBATCH --output=logs/sr-%A_%a.out
#SBATCH --error=logs/sr-%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH --array=0-15

# Super-resolve small SeaTurtleID2022 images using DRCT-L x4.
# Array job: 16 tasks, each processing ~395 images.
#
# Usage:
#   sbatch jobs/run-sr-turtles.sbatch
#
# After completion, merge manifests:
#   cat artifacts/sr-turtles/manifest_chunk*.csv | head -1 > artifacts/sr-turtles/manifest.csv
#   tail -q -n+2 artifacts/sr-turtles/manifest_chunk*.csv >> artifacts/sr-turtles/manifest.csv

set -euo pipefail

EXP_DIR="$SLURM_SUBMIT_DIR"
VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"

mkdir -p "$EXP_DIR/logs"

echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID | Node: $SLURM_NODELIST | $(date)"

# Share weights dir across tasks (first task downloads, rest use cache)
export HF_HOME="$HOME/scratch/animalclef-2026/.cache/huggingface"
export TORCH_HOME="$HOME/scratch/animalclef-2026/.cache/torch"

cd "$EXP_DIR"

"$VENV/bin/python" scripts/apply_sr_turtles.py \
    --chunk "$SLURM_ARRAY_TASK_ID" \
    --num-chunks "$SLURM_ARRAY_TASK_COUNT" \
    "$@"

echo "Done: $(date)"
