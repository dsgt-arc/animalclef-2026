#!/bin/bash
#SBATCH --job-name=lynx_lgbm
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=slurm/logs/lynx_lgbm-%j.out
#SBATCH --error=slurm/logs/lynx_lgbm-%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
DATA_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${DATA_DIR}/.venv"

# ── Experiment flags (set via env vars) ───────────────────────────────────────
# COLOR_NORM: 1 to enable CLAHE nighttime preprocessing
COLOR_NORM="${COLOR_NORM:-1}"
# UV_SPACE: 1 to enable UV-space local feature matching (Fauna textures)
UV_SPACE="${UV_SPACE:-1}"
# TRAIN_SR: 1 to train + apply SR denoising model on nighttime images
TRAIN_SR="${TRAIN_SR:-0}"
# SR_CKPT: path to pre-trained SR checkpoint (skip training)
SR_CKPT="${SR_CKPT:-}"
# FAUNA_CACHE: path to Fauna structural features (.npy)
FAUNA_CACHE="${FAUNA_CACHE:-}"

# Build tag from enabled features
TAG="lgbm"
[ "$UV_SPACE" = "1" ] && TAG="${TAG}_uv"
[ "$COLOR_NORM" = "1" ] && TAG="${TAG}_cn"
[ "$TRAIN_SR" = "1" ] || [ -n "$SR_CKPT" ] && TAG="${TAG}_sr"
[ -n "$FAUNA_CACHE" ] && TAG="${TAG}_fauna"

OUTPUT_DIR="${DATA_DIR}/results/lynx_${TAG}"
CACHE_DIR="${DATA_DIR}/lynx_lgbm_cache_${TAG}"

mkdir -p "${CODE_DIR}/slurm/logs"
mkdir -p "$CACHE_DIR"

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load python/3.11
module load cuda/12.6.1

if [ ! -d "$VENV" ]; then
    echo "[setup] Creating venv at $VENV"
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip -q

# Base requirements
pip install -r "${CODE_DIR}/requirements.txt" -q

# Extra deps for LightGBM + Leiden + kornia LightGlue experiment
pip install lightgbm python-igraph leidenalg -q
pip install kornia kornia-rs -q

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())')"
nvidia-smi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Run experiment ────────────────────────────────────────────────────────────
cd "$CODE_DIR"

CMD="python src/lynx_lgbm_experiment.py \
    --data-dir $DATA_DIR \
    --output-dir $OUTPUT_DIR \
    --cache-dir $CACHE_DIR"

if [ "$COLOR_NORM" = "1" ]; then
    CMD="$CMD --color-norm"
fi

if [ "$UV_SPACE" = "1" ]; then
    UV_DIR="${UV_DIR:-${DATA_DIR}/lynx_cache/uv_textures}"
    if [ -d "$UV_DIR" ]; then
        CMD="$CMD --uv-cache $UV_DIR"
    else
        echo "WARNING: UV texture cache not found at $UV_DIR"
    fi
fi

if [ "$TRAIN_SR" = "1" ]; then
    CMD="$CMD --train-sr"
fi

if [ -n "$SR_CKPT" ] && [ -f "$SR_CKPT" ]; then
    CMD="$CMD --sr-ckpt $SR_CKPT"
fi

if [ -n "$FAUNA_CACHE" ] && [ -f "$FAUNA_CACHE" ]; then
    CMD="$CMD --fauna-cache $FAUNA_CACHE"
fi

echo "═══════════════════════════════════════════════"
echo "  Lynx LightGBM Pair-Classifier Experiment"
echo "  Color norm: $COLOR_NORM"
echo "  UV-space matching: $UV_SPACE"
echo "  Train SR: $TRAIN_SR"
echo "  SR ckpt: ${SR_CKPT:-none}"
echo "  Fauna cache: ${FAUNA_CACHE:-none}"
echo "  Tag: $TAG"
echo "  Output: $OUTPUT_DIR"
echo "═══════════════════════════════════════════════"

eval $CMD
