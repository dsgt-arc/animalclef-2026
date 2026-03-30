#!/bin/bash
#SBATCH --job-name=gf-single
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qembers
#SBATCH --output=logs/single-%j.out

# Diagnostic: fuse + render from a single surfel file to check per-image quality.
# Usage:
#   sbatch jobs/debug_single_view.sbatch                    # uses largest surfel
#   sbatch jobs/debug_single_view.sbatch img_20712          # specific image

set -eu

IMAGE_ID=${1:-img_20668}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Diagnostic: Single-view surfel render"
echo "Image: ${IMAGE_ID}"
echo "=============================================="
date
echo ""

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Installing dependencies..."
uv sync
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
echo ""

SURFEL="artifacts/surfels/lynx_006/${IMAGE_ID}.npz"
if [ ! -f "$SURFEL" ]; then
    echo "ERROR: Surfel file not found: $SURFEL"
    exit 1
fi

# Create temp directory with just this one surfel
SINGLE_DIR="${TMPDIR}/single_surfels/lynx_006"
mkdir -p "$SINGLE_DIR"
cp "$SURFEL" "$SINGLE_DIR/"

# Fuse from single view
echo "=== Fuse (single view) ==="
uv run gf-fuse \
    --input "${TMPDIR}/single_surfels/" \
    --output artifacts/merged_single/ \
    --canonical artifacts/canonical.npz

# Render
echo ""
echo "=== Render ==="
uv run gf-render \
    --merged-dir artifacts/merged_single/ \
    --output artifacts/renders_single/ \
    --canonical artifacts/canonical.npz \
    --resolution 512

echo ""
echo "=== Done ==="
date
echo ""
echo "Outputs:"
ls -lh artifacts/renders_single/lynx_006/MULTIVIEW.png 2>/dev/null || echo "  (no render)"
ls -lh artifacts/merged_single/lynx_006.npz 2>/dev/null || echo "  (no fused)"
