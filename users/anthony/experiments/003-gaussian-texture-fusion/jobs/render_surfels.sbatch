#!/bin/bash
#SBATCH --job-name=gf-surfels
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=6 --mem-per-cpu=5G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qembers
#SBATCH --output=logs/surfels-%j.out

# Render surfel point clouds directly — no vertex fusion, no spatial blur.
# Usage:
#   sbatch jobs/render_surfels.sbatch              # PyTorch3D splatting (default)
#   sbatch jobs/render_surfels.sbatch scatter       # simple scatter mode

set -eu

MODE=${1:-pytorch3d}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Render Surfel Point Clouds (mode: ${MODE})"
echo "=============================================="
date
echo ""

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Installing dependencies..."
uv sync

if [ "$MODE" = "pytorch3d" ]; then
    echo "Installing pytorch3d..."
    uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
fi
echo ""

echo "=== Render Surfels ==="
if [ "$MODE" = "pytorch3d" ]; then
    uv run gf-render-surfels \
        --surfels-dir artifacts/raw/surfels/ \
        --output artifacts/output/renders_surfels/ \
        --resolution 512 \
        --pytorch3d
else
    uv run gf-render-surfels \
        --surfels-dir artifacts/raw/surfels/ \
        --output artifacts/output/renders_surfels/ \
        --resolution 512 \
        --point-size 3
fi

echo ""
echo "=== Done ==="
date
echo ""
echo "Outputs:"
ls -lh artifacts/output/renders_surfels/*/MULTIVIEW.png 2>/dev/null || echo "  (no renders)"
