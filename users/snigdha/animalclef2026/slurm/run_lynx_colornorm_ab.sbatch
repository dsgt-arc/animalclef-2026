#!/bin/bash
#SBATCH --job-name=lynx_cn_ab
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_cn_ab-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_cn_ab-%j.err

# A/B comparison: embedding-only pipeline WITH vs WITHOUT color normalization.
# No Fauna3D, no UV, no keypoints.  Pure embedding similarity → DBSCAN → ARI.
# Set COLOR_NORM=1 or COLOR_NORM=0 when submitting.

set -euo pipefail

CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"

COLOR_NORM="${COLOR_NORM:-0}"

if [ "$COLOR_NORM" = "1" ]; then
    TAG="with_colornorm"
else
    TAG="no_colornorm"
fi
OUTPUT_DIR="${SCRATCH_DIR}/results/lynx_emb_${TAG}"
CACHE_DIR="${SCRATCH_DIR}/lynx_cache_${TAG}"

mkdir -p "${SCRATCH_DIR}/lynx_logs"
mkdir -p "$CACHE_DIR"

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
    COLOR_NORM_FLAG="--color-norm"
fi

echo "═══════════════════════════════════════════════"
echo "  Lynx Embedding-Only A/B Test"
echo "  Color normalization: $COLOR_NORM ($TAG)"
echo "  Embedding: miewid-msv3 (torso crop, masked)"
echo "  No Fauna. No UV. No keypoints."
echo "═══════════════════════════════════════════════"

PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" python -m lynx_pipeline.run_pipeline \
    --data-dir "$SCRATCH_DIR" \
    --metadata metadata.csv \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "$CACHE_DIR" \
    --device cuda \
    --batch-size 16 \
    --w-keypoint 0.0 \
    --w-embedding 1.0 \
    --w-structure 0.0 \
    --erosion-kernel 10 \
    --emb-model miewid-msv3 \
    --emb-crop-mode torso \
    --disk-max-keypoints 4096 \
    --lightglue-threshold 0.05 \
    --keypoint-candidate-topk 150 \
    --keypoint-min-matches 2 \
    --structure-backend dinov2 \
    --skip-keypoints \
    $COLOR_NORM_FLAG

echo "Done. Results in ${OUTPUT_DIR}/"
