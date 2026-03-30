#!/bin/bash
#SBATCH --job-name=lynx-phase2
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH -p inferno
#SBATCH -t120
#SBATCH --output=logs/phase2-%j.out

# Usage: sbatch jobs/phase2_stitching.sbatch
#
# Phase 2: Texture Stitching
# - Computes quality weights for each UV texture
# - Blends multiple views into composite textures
# CPU-only, no GPU required

set -eu

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}

echo "=============================================="
echo "Job: Lynx Phase 2 - Texture Stitching"
echo "=============================================="
hostname
date
echo ""

# Setup paths
scratch_dir=$(realpath ~/scratch/animalclef-2026)
repo_dir=$(pwd)

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Repo dir: $repo_dir"
echo "Scratch dir: $scratch_dir"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync

# Verify UV textures exist
if [ ! -d "artifacts/uv_textures" ]; then
    echo "ERROR: UV textures not found. Run phase1_inference.sbatch first."
    exit 1
fi

NUM_TEXTURES=$(find artifacts/uv_textures -name "*_uv.png" 2>/dev/null | wc -l)
echo "Found $NUM_TEXTURES UV textures"
echo ""

# Run stitching tests
echo "Running stitching tests..."
uv run pytest tests/test_visibility.py tests/test_quality.py tests/test_blender.py -v --tb=short || {
    echo "ERROR: Stitching tests failed!"
    exit 1
}

# Phase 2: Texture stitching
echo ""
echo "=== Phase 2: Stitching ==="
uv run lynx-stitch \
    --input artifacts/uv_textures/ \
    --output artifacts/composite_textures/ \
    --method weighted_average

echo ""
echo "=== Phase 2 Complete ==="
date
echo ""
echo "Outputs:"
echo "  - Composite textures: artifacts/composite_textures/"
NUM_COMPOSITES=$(find artifacts/composite_textures -name "*_composite.png" 2>/dev/null | wc -l)
echo "  - Generated $NUM_COMPOSITES composite textures"
