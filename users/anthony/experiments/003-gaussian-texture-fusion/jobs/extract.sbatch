#!/bin/bash
#SBATCH --job-name=gf-extract
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t480 -qembers
#SBATCH --output=logs/extract-%j.out

# Usage:
#   sbatch jobs/extract.sbatch                  # all individuals
#   sbatch jobs/extract.sbatch lynx_006         # specific individual
#
# Runs Phase 1 (extract surfels) + Phase 2 (fuse) for each individual.

set -eu

INDIVIDUAL=${1:-}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Gaussian Texture Fusion - Extract + Fuse"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
scratch_dir=$(realpath ~/scratch/animalclef-2026)
repo_root=$(git rev-parse --show-toplevel)
fauna_checkpoint="${repo_root}/vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"

# 002's prepared directory (256x256 images)
prepared_dir="${repo_root}/users/anthony/experiments/002-lynx-texture-stitching/artifacts/prepared"

# CzechLynx root with high-res originals
export CZECHLYNX_ROOT="${scratch_dir}/data/czechlynx"

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Repo root: $repo_root"
echo "Fauna checkpoint: $fauna_checkpoint"
echo "Prepared dir: $prepared_dir"
echo "CzechLynx root: $CZECHLYNX_ROOT"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync

echo "Installing nvdiffrast..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
echo "Installing pytorch3d..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
echo ""

# Preflight checks
echo "Running preflight checks..."
uv run pytest tests/test_preflight.py -v --tb=short -k "not topology" || {
    echo "ERROR: Preflight checks failed!"
    exit 1
}

# Build individual filter flag
INDIVIDUAL_FLAG=""
if [ -n "$INDIVIDUAL" ]; then
    INDIVIDUAL_FLAG="--individuals $INDIVIDUAL"
fi

# Phase 0: Build consensus canonical mesh (if not already done)
CANONICAL="artifacts/raw/canonical.npz"
if [ ! -f "$CANONICAL" ]; then
    echo ""
    echo "=== Phase 0: Build Consensus Canonical Mesh ==="
    # Encode ALL individuals for a species-level canonical mesh —
    # do not filter by $INDIVIDUAL_FLAG here.
    uv run gf-canonical \
        --prepared-dir "${prepared_dir}" \
        --output "${CANONICAL}" \
        --checkpoint "${fauna_checkpoint}"
else
    echo ""
    echo "Canonical mesh already exists: ${CANONICAL}"
fi

# Phase 1: Extract surfels
echo ""
echo "=== Phase 1: Extract Surfels ==="
uv run gf-extract \
    --prepared-dir "${prepared_dir}" \
    --highres-root "${CZECHLYNX_ROOT}" \
    --canonical "${CANONICAL}" \
    --output artifacts/raw/surfels/ \
    --checkpoint "${fauna_checkpoint}" \
    --metadata-csv "${CZECHLYNX_ROOT}/metadata.csv" \
    --no-color-norm \
    --force \
    $INDIVIDUAL_FLAG

# Phase 2: Fuse
echo ""
echo "=== Phase 2: Gaussian Surfel Fusion ==="
uv run gf-fuse \
    --input artifacts/raw/surfels/ \
    --output artifacts/processed/merged/ \
    --canonical "${CANONICAL}"

echo ""
echo "=== Extract + Fuse Complete ==="
date

echo ""
echo "Outputs:"
echo "  - Canonical mesh: ${CANONICAL}"
echo "  - Surfels: artifacts/raw/surfels/"
echo "  - Fused: artifacts/processed/merged/"
ls -lh artifacts/processed/merged/*.npz 2>/dev/null || echo "  (no merged files found)"
