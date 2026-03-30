#!/bin/bash
#SBATCH --job-name=lynx-dense-test
#SBATCH --account=paceship-clef2026_animalclef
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

# Stage 2a: Sparse UV extraction (image pixel projection via screen-space rasterization)
# Use individual subdirectory as input to only process this animal
echo ""
echo "=== Stage 2a: Sparse UV Extraction (image pixels) ==="
uv run lynx-infer \
    --input "artifacts/prepared/${INDIVIDUAL}/" \
    --output "artifacts/fauna_outputs_sparse/${INDIVIDUAL}/" \
    --checkpoint "${fauna_checkpoint}" \
    --force

# Stage 2b: Dense UV extraction (cylindrical projection + MLP)
echo ""
echo "=== Stage 2b: Dense UV Extraction (MLP) ==="
uv run lynx-infer \
    --input "artifacts/prepared/${INDIVIDUAL}/" \
    --output "artifacts/fauna_outputs_dense/${INDIVIDUAL}/" \
    --checkpoint "${fauna_checkpoint}" \
    --dense \
    --force

# Stage 2c: Hybrid UV extraction (real pixels in cylindrical UV + MLP fallback)
echo ""
echo "=== Stage 2c: Hybrid UV Extraction (real pixels + MLP) ==="
uv run lynx-infer \
    --input "artifacts/prepared/${INDIVIDUAL}/" \
    --output "artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/" \
    --checkpoint "${fauna_checkpoint}" \
    --hybrid \
    --force

# Stage 3: Composite + multiview render (multiple blend strategies)
for blend in sharpest median mean; do
    echo ""
    echo "=== Stage 3: Multiview Render (${blend}) ==="
    uv run python scripts/render_multiview.py \
        --hybrid-dir "artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/" \
        --prepared-dir "artifacts/prepared/${INDIVIDUAL}/" \
        --checkpoint "${fauna_checkpoint}" \
        --output "artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/MULTIVIEW_${blend}.png" \
        --blend "${blend}"
done

echo ""
echo "=== Test Complete ==="
date
echo ""

echo "Outputs:"
echo "  - Prepared images: artifacts/prepared/${INDIVIDUAL}/"
echo "  - Sparse UV outputs: artifacts/fauna_outputs_sparse/${INDIVIDUAL}/"
echo "  - Dense UV outputs: artifacts/fauna_outputs_dense/${INDIVIDUAL}/"
echo "  - Hybrid UV outputs: artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/"
echo "  - Multiview renders: artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/MULTIVIEW_*.png"

# Count files for all modes
for mode in sparse dense hybrid; do
    out_dir="artifacts/fauna_outputs_${mode}/${INDIVIDUAL}"
    n_uv=$(find "${out_dir}/" -name "*_uv.png" 2>/dev/null | wc -l)
    echo ""
    echo "${mode} UV textures: ${n_uv}"
    ls -lh "${out_dir}/"*_uv.png 2>/dev/null | head -3 || true
done
echo ""
echo ""
echo "Multiview renders:"
ls -lh "artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/MULTIVIEW_"*.png 2>/dev/null || echo "  (not found)"
echo ""
echo "Composites:"
ls -lh "artifacts/fauna_outputs_hybrid/${INDIVIDUAL}/COMPOSITE_"*.png 2>/dev/null || echo "  (not found)"
