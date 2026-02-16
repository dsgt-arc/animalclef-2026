#!/bin/bash
#SBATCH --job-name=gf-render
#SBATCH --account=paceship-dsgt_clef2026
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
repo_root=$(git rev-parse --show-toplevel)
fauna_checkpoint="${repo_root}/vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
prepared_dir="${repo_root}/users/anthony/experiments/002-lynx-texture-stitching/artifacts/prepared"

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Installing dependencies..."
uv sync

echo "Installing nvdiffrast..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
echo "Installing pytorch3d..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
echo ""

# Render
echo "=== Phase 3: Render Multiview Grids ==="
uv run gf-render \
    --merged-dir artifacts/merged/ \
    --output artifacts/renders/ \
    --checkpoint "${fauna_checkpoint}" \
    --prepared-dir "${prepared_dir}" \
    --resolution 512

echo ""
echo "=== Render Complete ==="
date

echo ""
echo "Outputs:"
ls -lh artifacts/renders/*/MULTIVIEW.png 2>/dev/null || echo "  (no renders found)"
