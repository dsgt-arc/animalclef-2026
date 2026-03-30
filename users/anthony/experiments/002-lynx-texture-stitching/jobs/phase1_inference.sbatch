#!/bin/bash
#SBATCH --job-name=lynx-phase1
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t480 -qembers
#SBATCH --output=logs/phase1-%j.out

# Usage:
#   sbatch jobs/phase1_inference.sbatch                                           # run all images
#   sbatch -J lynx-phase1-s0 --dependency=singleton jobs/phase1_inference.sbatch 0 10  # shard 0 of 10
#   for i in $(seq 0 9); do sbatch -J lynx-phase1-s$i --dependency=singleton jobs/phase1_inference.sbatch $i 10; done
#
# Phase 1: Fauna Inference and UV Extraction
# - Prepares CzechLynx data for Fauna format
# - Runs Fauna 3D reconstruction on each image
# - Extracts UV textures from reconstructions
# Requires GPU for nvdiffrast rasterization

set -eu

SHARD=${1:-}
NUM_SHARDS=${2:-}

if [ -n "$SHARD" ] && [ -z "$NUM_SHARDS" ]; then
    echo "ERROR: shard index requires num_shards (usage: $0 SHARD NUM_SHARDS)"
    exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Lynx Phase 1 - Fauna Inference"
if [ -n "$SHARD" ]; then
    echo "Shard: $SHARD / $NUM_SHARDS"
fi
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
echo "Installing pytorch3d..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git

# Preflight checks - fail fast if prerequisites are missing
echo ""
echo "Running preflight checks..."
uv run pytest tests/test_preflight.py -v --tb=short || {
    echo "ERROR: Preflight checks failed! See above for setup instructions."
    exit 1
}

# Stage 1: Data preparation (idempotent - skips existing outputs)
echo ""
echo "=== Stage 1: Data Preparation ==="
uv run lynx-prepare \
    --dataset czechlynx \
    --root "${CZECHLYNX_ROOT}" \
    --output artifacts/prepared/ \
    --size 256

# Stage 2: Fauna inference + UV extraction (idempotent - skips existing outputs)
echo ""
echo "=== Stage 2: Fauna Inference + UV Extraction ==="
shard_args=""
if [ -n "$SHARD" ]; then
    shard_args="--shard $SHARD --num-shards $NUM_SHARDS"
fi
uv run lynx-infer \
    --input artifacts/prepared/ \
    --output artifacts/fauna_outputs/ \
    --checkpoint "${fauna_checkpoint}" \
    $shard_args

echo ""
echo "=== Phase 1 Complete ==="
date
echo ""
echo "Outputs:"
echo "  - Prepared images: artifacts/prepared/"
echo "  - Fauna outputs: artifacts/fauna_outputs/"
find artifacts -type f | wc -l | xargs -I {} echo "  - Total files: {}"
