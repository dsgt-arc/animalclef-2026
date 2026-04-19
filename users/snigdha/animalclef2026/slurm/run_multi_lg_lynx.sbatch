#!/bin/bash
#SBATCH --job-name=multi_lg_lynx
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/multi_lg_lynx-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/multi_lg_lynx-%j.err

# Multi-descriptor LightGlue ensemble for Lynx re-ID.
# Backends: DISK + SIFT  (precomputed kp → LightGlue matching)
# Pre-filter: top-100 DINOv2 candidates per image
# Optional: COLOR_NORM=1 to apply nighttime color normalization

set -euo pipefail

CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"

COLOR_NORM="${COLOR_NORM:-1}"
TOPK="${TOPK:-100}"
BACKENDS="${BACKENDS:-disk sift}"

if [ "$COLOR_NORM" = "1" ]; then
    TAG="cn"
else
    TAG="nocn"
fi
OUTPUT_DIR="${SCRATCH_DIR}/results/multi_lg_lynx_${TAG}"
CACHE_DIR="${SCRATCH_DIR}/multi_lg_cache_lynx_${TAG}"

mkdir -p "${SCRATCH_DIR}/lynx_logs"

module purge
module load python/3.11
module load cuda/12.6.1

if [ ! -d "$VENV" ]; then
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip -q
pip install -r "${CODE_DIR}/requirements.txt" -q
pip install -r "${CODE_DIR}/requirements_lynx.txt" -q

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())')"
nvidia-smi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$CODE_DIR"

# Build color-norm flag
COLOR_NORM_FLAG=""
if [ "$COLOR_NORM" = "1" ]; then
    COLOR_NORM_FLAG="--color-norm-species lynx"
fi

echo "═══════════════════════════════════════════════"
echo "  Multi-Descriptor LightGlue — Lynx Only"
echo "  Backends: $BACKENDS"
echo "  Top-K candidates: $TOPK"
echo "  Color normalization: $COLOR_NORM"
echo "═══════════════════════════════════════════════"

PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" python -m multi_lightglue.run \
    --data-dir "$SCRATCH_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "$CACHE_DIR" \
    --device cuda \
    --max-keypoints 2048 \
    --backends $BACKENDS \
    --datasets LynxID2025 \
    --topk-candidates "$TOPK" \
    $COLOR_NORM_FLAG \
    --eval-only

echo "Done. Results in ${OUTPUT_DIR}/"
