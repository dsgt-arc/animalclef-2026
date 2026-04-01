#!/bin/bash
#SBATCH --job-name=turtle-enhance
#SBATCH --output=logs/enhance-%A_%a.out
#SBATCH --error=logs/enhance-%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -p cpu-small
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH --array=0-7

# Generate enhanced grayscale + variance mask dataset.
# Array job: 8 tasks, each processing ~1,150 images.
# CPU-only (no GPU needed). ~15 min per task.
#
# Output: ~/scratch/animalclef-2026/artifacts/turtle-enhanced-512/
#   train/{identity}/{stem}/rgb.png   (grayscale enhanced, 512x512)
#   train/{identity}/{stem}/mask.png  (variance+convex hull mask, 512x512)
#   test/{stem}/rgb.png
#   test/{stem}/mask.png

set -euo pipefail

VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID | $(date)"

"$VENV/bin/python" scripts/prepare_enhanced_dataset.py \
    --chunk "$SLURM_ARRAY_TASK_ID" \
    --num-chunks "$SLURM_ARRAY_TASK_COUNT" \
    "$@"

echo "Done: $(date)"
