#!/bin/bash
#SBATCH --job-name=gf-render
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qembers
#SBATCH --output=logs/render-%j.out

# Usage:
#   sbatch jobs/render.sbatch
#
# Renders multiview grids for all merged individuals.

set -eu

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Gaussian Texture Fusion - Render"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Installing dependencies..."
uv sync

echo "Installing nvdiffrast..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
echo ""

# Render (no Fauna needed — loads canonical mesh directly from npz)
echo "=== Phase 3: Render Multiview Grids ==="
uv run gf-render \
    --merged-dir artifacts/processed/merged/ \
    --output artifacts/output/renders/ \
    --canonical artifacts/raw/canonical.npz \
    --resolution 512

echo ""
echo "=== Render Complete ==="
date

echo ""
echo "Outputs:"
ls -lh artifacts/output/renders/*/MULTIVIEW.png 2>/dev/null || echo "  (no renders found)"
