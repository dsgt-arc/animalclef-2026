#!/bin/bash
#SBATCH --job-name=001-iter-uv
#SBATCH --account=paceship-clef2026_animalclef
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
UNWRAP_METHOD="${UNWRAP_METHOD:-remap}"
UV_SIGMA="${UV_SIGMA:-0.0}"
LAMBDA_PROX="${LAMBDA_PROX:-1.0}"
LAMBDA_CONF="${LAMBDA_CONF:-0.0}"
ARCH="${ARCH:-siren}"

echo "=== Iterating on ${IMAGE_ID} (arch=${ARCH}, prox=${LAMBDA_PROX}, conf=${LAMBDA_CONF}, ${PRETRAIN}+${TRAIN} epochs, batch=${BATCH}, unwrap=${UNWRAP_METHOD}, sigma=${UV_SIGMA}) ==="

tb_dir="${scratch_dir}/artifacts/001-unwrapping/logs/tensorboard-iter"

# Build descriptive output filename encoding hyperparameters
OUT_NAME="${IMAGE_ID}-${ARCH}-prox${LAMBDA_PROX}-conf${LAMBDA_CONF}"
if [ "$(echo "$UV_SIGMA > 0" | bc -l)" -eq 1 ]; then
    OUT_NAME="${OUT_NAME}-sigma${UV_SIGMA}"
fi

uv run python scripts/train_uv.py train-single \
    "${scratch_dir}/data/SealIDSegmented/full images/segmented_query/${IMAGE_ID}.jpg" \
    "${scratch_dir}/artifacts/001-unwrapping/normals/${IMAGE_ID}.npy" \
    "artifacts/samples-mlp-iter/${OUT_NAME}.png" \
    --proxy-uv-path "${scratch_dir}/artifacts/001-unwrapping/uv-lscm/${IMAGE_ID}.npy" \
    --pretrain-epochs "$PRETRAIN" \
    --train-epochs "$TRAIN" \
    --batch-size "$BATCH" \
    --architecture "$ARCH" \
    --lambda-prox "$LAMBDA_PROX" \
    --lambda-conformal "$LAMBDA_CONF" \
    --unwrap-method "$UNWRAP_METHOD" \
    --uv-sigma "$UV_SIGMA" \
    --tb-dir "$tb_dir"

echo "TensorBoard: tensorboard --logdir ${tb_dir}"

echo "End: $(date)"
