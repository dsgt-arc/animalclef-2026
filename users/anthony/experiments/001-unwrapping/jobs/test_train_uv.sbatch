#!/bin/bash
#SBATCH --job-name=001-test-uv
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -t30 -qembers
#SBATCH --output=logs/slurm-test-uv-%j.out

set -e

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

# Setup environment for PACE cluster
scratch_dir=$(realpath ~/scratch/animalclef-2026)

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export HF_HOME=$scratch_dir/.cache/huggingface
export TORCH_HOME=$scratch_dir/.cache/torch

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
mkdir -p artifacts logs

echo "Installing dependencies (including dev)..."
uv sync --extra dev

echo "=== Running unit tests ==="
uv run python -m pytest tests/test_uv_network.py -v

echo ""
echo "=== Training single image (aadqxb, 50 pretrain + 100 train, LSCM proxy) ==="
uv run python scripts/train_uv.py train-single \
    "${scratch_dir}/data/SealIDSegmented/full images/segmented_query/aadqxb.jpg" \
    "${scratch_dir}/artifacts/001-unwrapping/normals/aadqxb.npy" \
    "${scratch_dir}/artifacts/001-unwrapping/test_aadqxb_mlp.png" \
    --proxy-uv-path "${scratch_dir}/artifacts/001-unwrapping/uv-lscm/aadqxb.npy" \
    --pretrain-epochs 50 --train-epochs 100

echo ""
echo "=== Training batch (limit=5, single shard) ==="
uv run python scripts/train_uv.py train \
    --limit 5 --save-textures --verbose

echo "End: $(date)"
