#!/bin/bash
#SBATCH --job-name=dinov3-eval
#SBATCH --output=logs/eval-%j.out
#SBATCH --error=logs/eval-%j.err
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

# All commands run from 007 directory using 007's venv
# (lizard-scales is a path dep, so both CLIs are available)
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

EXP006="$(cd ../006-horned-lizard-scales && pwd)"

export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

ROUND05_ANN="artifacts/annotation-round-05/annotations.json"
ROUND05_META="artifacts/annotation-round-05/tile_metadata.json"

uv sync

echo "========================================="
echo "Model A: UNet + focal (006 baseline)"
echo "========================================="
uv run lizard-scales predict \
  --model "$EXP006/artifacts/models/round-04/best.pth" \
  --mask-dir artifacts/masks \
  --output-dir artifacts/detections-unet-focal-r04 \
  --device cuda
uv run lizard-scales evaluate \
  --annotations "$ROUND05_ANN" \
  --tile-metadata "$ROUND05_META" \
  --detections artifacts/detections-unet-focal-r04

echo ""
echo "========================================="
echo "Model B: DINOv3 + OT loss"
echo "========================================="
uv run dinov3-scales predict \
  --model artifacts/models/dinov3-ot-r04/best.pth \
  --mask-dir artifacts/masks \
  --output-dir artifacts/detections-dinov3-ot-r04 \
  --device cuda
uv run lizard-scales evaluate \
  --annotations "$ROUND05_ANN" \
  --tile-metadata "$ROUND05_META" \
  --detections artifacts/detections-dinov3-ot-r04

echo ""
echo "========================================="
echo "Model C: DINOv3 + focal loss"
echo "========================================="
uv run dinov3-scales predict \
  --model artifacts/models/dinov3-focal-r04/best.pth \
  --mask-dir artifacts/masks \
  --output-dir artifacts/detections-dinov3-focal-r04 \
  --device cuda
uv run lizard-scales evaluate \
  --annotations "$ROUND05_ANN" \
  --tile-metadata "$ROUND05_META" \
  --detections artifacts/detections-dinov3-focal-r04

echo ""
echo "========================================="
echo "COMPARISON COMPLETE"
echo "========================================="
