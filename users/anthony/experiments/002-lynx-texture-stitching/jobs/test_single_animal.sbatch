#!/bin/bash
#SBATCH --job-name=lynx-dense-test
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qembers
#SBATCH --output=logs/dense-test-%j.out

# Usage:
#   sbatch jobs/test_single_animal.sbatch                    # test lynx_006 with dense UV
#   sbatch jobs/test_single_animal.sbatch lynx_007           # test specific individual
#
# Quick test script for dense UV extraction on a single animal.
# Processes ~45 images in ~2-3 minutes with dense cylindrical projection.

set -eu

INDIVIDUAL=${1:-lynx_006}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Dense UV Test - ${INDIVIDUAL}"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
scratch_dir=$(realpath ~/scratch/animalclef-2026)
repo_dir=$(pwd)
repo_root=$(git rev-parse --show-toplevel)
fauna_checkpoint="${repo_root}/vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

export CZECHLYNX_ROOT="${scratch_dir}/data/czechlynx"

echo "Repo dir: $repo_dir"
echo "Individual: $INDIVIDUAL"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo "CzechLynx: $CZECHLYNX_ROOT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync

# Install CUDA extensions (not in pyproject.toml, require --no-build-isolation)
echo "Installing nvdiffrast..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
echo "Installing pytorch3d..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git

# Preflight checks
echo ""
echo "Running preflight checks..."
uv run pytest tests/test_preflight.py -v --tb=short || {
    echo "ERROR: Preflight checks failed!"
    exit 1
}

# Stage 1: Data preparation (only specified individual)
echo ""
echo "=== Stage 1: Prepare ${INDIVIDUAL} ==="
uv run lynx-prepare \
    --dataset czechlynx \
    --root "${CZECHLYNX_ROOT}" \
    --output artifacts/prepared/ \
    --size 256 \
    --individuals "${INDIVIDUAL}"

# Stage 2: Dense UV extraction
# Use individual subdirectory as input to only process this animal
# Note: --save-mesh disabled because DMTet meshes are huge (~50MB compressed each)
echo ""
echo "=== Stage 2: Dense UV Extraction ==="
uv run lynx-infer \
    --input "artifacts/prepared/${INDIVIDUAL}/" \
    --output "artifacts/fauna_outputs_dense/${INDIVIDUAL}/" \
    --checkpoint "${fauna_checkpoint}" \
    --dense \
    --force

echo ""
echo "=== Test Complete ==="
date
echo ""

out_dir="artifacts/fauna_outputs_dense/${INDIVIDUAL}"
echo "Outputs:"
echo "  - Prepared images: artifacts/prepared/${INDIVIDUAL}/"
echo "  - Dense UV outputs: ${out_dir}/"

# Show sample outputs
echo ""
echo "Sample outputs:"
ls -la "${out_dir}/" 2>/dev/null | head -20 || echo "  (no outputs yet)"

# Count files
n_uv=$(find "${out_dir}/" -name "*_uv.png" 2>/dev/null | wc -l)
n_render=$(find "${out_dir}/" -name "*_render.png" 2>/dev/null | wc -l)
echo ""
echo "Total UV textures generated: ${n_uv}"
echo "Total renders generated: ${n_render}"

# Show file sizes
echo ""
echo "Sample file sizes:"
ls -lh "${out_dir}/"*_uv.png 2>/dev/null | head -5 || true
ls -lh "${out_dir}/"*_render.png 2>/dev/null | head -3 || true
