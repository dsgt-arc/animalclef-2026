#!/bin/bash
#SBATCH --job-name=001-iter-uv
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -t60 -qembers
#SBATCH --output=logs/slurm-iterate-%j.out

set -e

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

# Setup environment
scratch_dir=$(realpath ~/scratch/animalclef-2026)

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export TORCH_HOME=$scratch_dir/.cache/torch

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
mkdir -p artifacts/samples-mlp-iter logs

echo "Installing dependencies..."
uv sync

# Use sample aadqxb for iteration
IMAGE_ID="${IMAGE_ID:-aadqxb}"
PRETRAIN="${PRETRAIN:-100}"
TRAIN="${TRAIN:-300}"
BATCH="${BATCH:-4096}"

echo "=== Iterating on ${IMAGE_ID} (${PRETRAIN} pretrain + ${TRAIN} train, batch=${BATCH}) ==="

tb_dir="${scratch_dir}/artifacts/001-unwrapping/logs/tensorboard-iter"

uv run python scripts/train_uv.py train-single \
    "${scratch_dir}/data/SealIDSegmented/full images/segmented_query/${IMAGE_ID}.jpg" \
    "${scratch_dir}/artifacts/001-unwrapping/normals/${IMAGE_ID}.npy" \
    "artifacts/samples-mlp-iter/${IMAGE_ID}.png" \
    --proxy-uv-path "${scratch_dir}/artifacts/001-unwrapping/uv-lscm/${IMAGE_ID}.npy" \
    --pretrain-epochs "$PRETRAIN" \
    --train-epochs "$TRAIN" \
    --batch-size "$BATCH" \
    --tb-dir "$tb_dir"

echo "TensorBoard: tensorboard --logdir ${tb_dir}"

echo "End: $(date)"
