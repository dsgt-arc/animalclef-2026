#!/bin/bash
#SBATCH --job-name=lynx-phase1
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t360 -qembers
#SBATCH --output=logs/phase1-%j.out

# Usage: sbatch jobs/phase1_inference.sbatch
#
# Phase 1: Fauna Inference and UV Extraction
# - Prepares CzechLynx data for Fauna format
# - Runs Fauna 3D reconstruction on each image
# - Extracts UV textures from reconstructions
# Requires GPU for nvdiffrast rasterization

set -eu

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}

echo "=============================================="
echo "Job: Lynx Phase 1 - Fauna Inference"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
scratch_dir=$(realpath ~/scratch/animalclef-2026)
repo_dir=$(pwd)

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

export CZECHLYNX_ROOT="${scratch_dir}/data/czechlynx"

echo "Repo dir: $repo_dir"
echo "Scratch dir: $scratch_dir"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo "CzechLynx: $CZECHLYNX_ROOT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync

# Install CUDA extensions (not in pyproject.toml, require --no-build-isolation)
echo "Installing nvdiffrast..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast

# Preflight checks - fail fast if prerequisites are missing
echo ""
echo "Running preflight checks..."
uv run pytest tests/test_preflight.py -v --tb=short || {
    echo "ERROR: Preflight checks failed! See above for setup instructions."
    exit 1
}

# Phase 1a: Data preparation
echo ""
echo "=== Phase 1a: Data Preparation ==="
uv run lynx-prepare \
    --dataset czechlynx \
    --root "${scratch_dir}/data/czechlynx" \
    --output artifacts/prepared/ \
    --size 256

# Phase 1b: Fauna inference + UV extraction
echo ""
echo "=== Phase 1b: Fauna Inference ==="
uv run lynx-inference \
    --input artifacts/prepared/ \
    --output artifacts/fauna_outputs/

# Phase 1c: Extract UV textures
echo ""
echo "=== Phase 1c: UV Extraction ==="
uv run lynx-extract-uv \
    --input artifacts/prepared/ \
    --fauna-outputs artifacts/fauna_outputs/ \
    --output artifacts/uv_textures/

echo ""
echo "=== Phase 1 Complete ==="
date
echo ""
echo "Outputs:"
echo "  - Prepared images: artifacts/prepared/"
echo "  - Fauna outputs: artifacts/fauna_outputs/"
echo "  - UV textures: artifacts/uv_textures/"
find artifacts -type f | wc -l | xargs -I {} echo "  - Total files: {}"
