#!/bin/bash
#SBATCH --job-name=001-sweep
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
#SBATCH -t60 -qembers
#SBATCH --output=logs/slurm-sweep-%A_%a.out

set -e

echo "Job ID: $SLURM_JOB_ID | Array: $SLURM_ARRAY_TASK_ID | Node: $SLURM_NODELIST | Start: $(date)"

# Setup environment
scratch_dir=$(realpath ~/scratch/animalclef-2026)

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export TORCH_HOME=$scratch_dir/.cache/torch

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
mkdir -p artifacts/samples-mlp-iter logs

echo "Installing dependencies..."
uv sync

IMAGE_ID="aadqxb"
PRETRAIN=100
TRAIN=300
BATCH=4096

base_args=(
    "${scratch_dir}/data/SealIDSegmented/full images/segmented_query/${IMAGE_ID}.jpg"
    "${scratch_dir}/artifacts/001-unwrapping/normals/${IMAGE_ID}.npy"
)
proxy_arg="--proxy-uv-path ${scratch_dir}/artifacts/001-unwrapping/uv-lscm/${IMAGE_ID}.npy"

case $SLURM_ARRAY_TASK_ID in
    0)
        # A: Baseline with more epochs (200+600=800)
        NAME="A-long"
        PRETRAIN=200
        TRAIN=600
        EXTRA_ARGS="--architecture fourier --lambda-prox 0.2 --lambda-conformal 0.1"
        ;;
    1)
        # B: Higher proxy weight (anchor closer to LSCM)
        NAME="B-highprox"
        EXTRA_ARGS="--architecture fourier --lambda-prox 0.5 --lambda-conformal 0.1"
        ;;
    2)
        # C: Higher conformal weight
        NAME="C-highconf"
        EXTRA_ARGS="--architecture fourier --lambda-prox 0.2 --lambda-conformal 0.5"
        ;;
    3)
        # D: SIREN architecture
        NAME="D-siren"
        EXTRA_ARGS="--architecture siren --lambda-prox 0.2 --lambda-conformal 0.1"
        ;;
esac

OUTPUT="artifacts/samples-mlp-iter/${IMAGE_ID}_${NAME}.png"
TB_DIR="${scratch_dir}/artifacts/001-unwrapping/logs/tensorboard-sweep/${NAME}"

echo "=== Config ${NAME}: pretrain=${PRETRAIN} train=${TRAIN} ==="
echo "    ${EXTRA_ARGS}"

uv run python scripts/train_uv.py train-single \
    "${base_args[@]}" \
    "$OUTPUT" \
    $proxy_arg \
    --pretrain-epochs "$PRETRAIN" \
    --train-epochs "$TRAIN" \
    --batch-size "$BATCH" \
    --tb-dir "$TB_DIR" \
    $EXTRA_ARGS

echo "End: $(date)"
