#!/bin/bash
#SBATCH --job-name=turtle-enhance-v2
#SBATCH --output=logs/enhance-v2-%A_%a.out
#SBATCH --error=logs/enhance-v2-%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH --array=0-7

# Full pipeline: FBCNN dejpeg → DRCT SR → grayscale enhance → variance mask
# Array job: 8 GPU tasks, each processing ~1,150 images.
#
# Output: ~/scratch/animalclef-2026/artifacts/turtle-enhanced-v2/
#   {split}/{identity}/{stem}/rgb.png   (grayscale enhanced, 512x512)
#   {split}/{identity}/{stem}/mask.png  (variance+convex hull mask, 512x512)

set -euo pipefail

VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export HF_HOME="$HOME/scratch/animalclef-2026/.cache/huggingface"
export TORCH_HOME="$HOME/scratch/animalclef-2026/.cache/torch"

echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID | Node: $SLURM_NODELIST | $(date)"

"$VENV/bin/python" scripts/prepare_enhanced_dataset_v2.py \
    --chunk "$SLURM_ARRAY_TASK_ID" \
    --num-chunks "$SLURM_ARRAY_TASK_COUNT" \
    "$@"

echo "Done: $(date)"
