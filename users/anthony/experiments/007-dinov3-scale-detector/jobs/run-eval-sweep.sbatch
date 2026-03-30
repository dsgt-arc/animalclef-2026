#!/bin/bash
#SBATCH --job-name=eval-sweep
#SBATCH --output=logs/eval-sweep-%j.out
#SBATCH --error=logs/eval-sweep-%j.err
#SBATCH --time=02:00:00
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

ROUND05_ANN="artifacts/annotation-round-05/annotations.json"
ROUND05_META="artifacts/annotation-round-05/tile_metadata.json"
THRESHOLDS="0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5"

uv sync

echo "========================================="
echo "Sweep: UNet + focal-count-auto (new)"
echo "========================================="
uv run dinov3-scales eval-sweep \
  --model artifacts/models/unet-focal-count-auto-r04/best.pth \
  --annotations "$ROUND05_ANN" \
  --tile-metadata "$ROUND05_META" \
  --mask-dir artifacts/masks \
  --thresholds "$THRESHOLDS" \
  --device cuda

echo ""
echo "========================================="
echo "Sweep: UNet + focal-count (baseline)"
echo "========================================="
uv run dinov3-scales eval-sweep \
  --model artifacts/models/unet-focal-count-r04/best.pth \
  --annotations "$ROUND05_ANN" \
  --tile-metadata "$ROUND05_META" \
  --mask-dir artifacts/masks \
  --thresholds "$THRESHOLDS" \
  --device cuda

echo ""
echo "========================================="
echo "SWEEP COMPLETE"
echo "========================================="
