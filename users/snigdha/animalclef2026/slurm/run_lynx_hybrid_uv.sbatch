#!/bin/bash
#SBATCH --job-name=lynx_hybrid_uv
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=8:00:00
#SBATCH --partition=gpu-l40s
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_hybrid_uv-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_hybrid_uv-%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"
LOG_DIR="${SCRATCH_DIR}/lynx_logs"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH_DIR}/results/lynx_hybrid_uv}"

mkdir -p "$LOG_DIR"
mkdir -p "${SCRATCH_DIR}/lynx_cache"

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

pip install -r "${CODE_DIR}/requirements.txt" -q
pip install -r "${CODE_DIR}/requirements_lynx.txt" -q
pip install hydra-core omegaconf einops imageio -q

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())')"
nvidia-smi

# L40S has 48 GiB VRAM — sufficient for Fauna in float32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Configuration ─────────────────────────────────────────────────────────────
cd "$CODE_DIR"

# Embedding model for global matching (original image space)
EMB_MODEL="${EMB_MODEL:-miewid-msv3}"
EMB_CROP_MODE="${EMB_CROP_MODE:-torso}"
EMB_MASK_BACKGROUND="${EMB_MASK_BACKGROUND:-1}"

# Structure backend (always fauna for hybrid UV mode)
STRUCT_BACKEND="${STRUCT_BACKEND:-fauna}"

# Hybrid UV fusion weights
W_GLOBAL="${W_GLOBAL:-0.5}"
W_UV_LOCAL="${W_UV_LOCAL:-0.3}"
W_UV_STRUCT="${W_UV_STRUCT:-0.2}"
UV_TEX_SIZE="${UV_TEX_SIZE:-512}"

# Color normalization (nighttime camera-trap enhancement)
COLOR_NORM="${COLOR_NORM:-1}"
CLAHE_CLIP="${CLAHE_CLIP:-3.0}"
TARGET_LUMINANCE="${TARGET_LUMINANCE:-128.0}"
LUMINANCE_THRESHOLD="${LUMINANCE_THRESHOLD:-60.0}"

# Super-resolution pre-enhancement
SR_ENHANCE="${SR_ENHANCE:-0}"
SR_CHECKPOINT="${SR_CHECKPOINT:-}"
SR_TRAIN="${SR_TRAIN:-0}"
SR_EPOCHS="${SR_EPOCHS:-30}"

# Standard pipeline params
EROSION="${EROSION:-10}"
DISK_MAX_KEYPOINTS="${DISK_MAX_KEYPOINTS:-4096}"
LIGHTGLUE_THRESHOLD="${LIGHTGLUE_THRESHOLD:-0.05}"
KEYPOINT_CANDIDATE_TOPK="${KEYPOINT_CANDIDATE_TOPK:-150}"
KEYPOINT_MIN_MATCHES="${KEYPOINT_MIN_MATCHES:-2}"

# Build flags
SKIP_SEG_FLAG=""
SKIP_KP_FLAG=""
EMB_MASK_FLAG=""
COLOR_NORM_FLAG=""
SR_ENHANCE_FLAG=""
SR_TRAIN_FLAG=""

if [ "${SKIP_SEG:-0}" = "1" ]; then SKIP_SEG_FLAG="--skip-segmentation"; fi
if [ "${SKIP_KP:-0}" = "1" ]; then SKIP_KP_FLAG="--skip-keypoints"; fi
if [ "$EMB_MASK_BACKGROUND" = "0" ]; then EMB_MASK_FLAG="--no-emb-mask-background"; fi
if [ "$COLOR_NORM" = "1" ]; then COLOR_NORM_FLAG="--color-norm"; fi
if [ "$SR_ENHANCE" = "1" ]; then SR_ENHANCE_FLAG="--sr-enhance"; fi
if [ "$SR_TRAIN" = "1" ]; then SR_TRAIN_FLAG="--sr-train"; fi

echo "═══════════════════════════════════════════════"
echo "  Lynx Hybrid UV Pipeline"
echo "  Mode: Global (original) + Local (UV space)"
echo "  Embedding model: $EMB_MODEL (crop=$EMB_CROP_MODE)"
echo "  Structure backend: $STRUCT_BACKEND"
echo "  Fusion: w_global=$W_GLOBAL  w_uv=$W_UV_LOCAL  w_struct=$W_UV_STRUCT"
echo "  UV texture size: $UV_TEX_SIZE"
echo "  Color normalization: $COLOR_NORM"
echo "  SR enhancement: $SR_ENHANCE"
echo "═══════════════════════════════════════════════"

PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" python -m lynx_pipeline.run_pipeline \
    --data-dir "$SCRATCH_DIR" \
    --metadata metadata.csv \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "${SCRATCH_DIR}/lynx_cache" \
    --device cuda \
    --batch-size 16 \
    --w-keypoint 0.0 \
    --w-embedding 0.5 \
    --w-structure 0.2 \
    --erosion-kernel "$EROSION" \
    --emb-model "$EMB_MODEL" \
    --emb-crop-mode "$EMB_CROP_MODE" \
    $EMB_MASK_FLAG \
    --disk-max-keypoints "$DISK_MAX_KEYPOINTS" \
    --lightglue-threshold "$LIGHTGLUE_THRESHOLD" \
    --keypoint-candidate-topk "$KEYPOINT_CANDIDATE_TOPK" \
    --keypoint-min-matches "$KEYPOINT_MIN_MATCHES" \
    --structure-backend "$STRUCT_BACKEND" \
    $SKIP_SEG_FLAG \
    $SKIP_KP_FLAG \
    --hybrid-uv \
    --uv-texture-size "$UV_TEX_SIZE" \
    --w-global "$W_GLOBAL" \
    --w-uv-local "$W_UV_LOCAL" \
    --w-uv-struct "$W_UV_STRUCT" \
    $COLOR_NORM_FLAG \
    --clahe-clip "$CLAHE_CLIP" \
    --target-luminance "$TARGET_LUMINANCE" \
    --luminance-threshold "$LUMINANCE_THRESHOLD" \
    $SR_ENHANCE_FLAG \
    $SR_TRAIN_FLAG \
    --sr-epochs "$SR_EPOCHS" \
    ${SR_CHECKPOINT:+--sr-checkpoint "$SR_CHECKPOINT"}

echo "Done. Results in ${OUTPUT_DIR}/"
