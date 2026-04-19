#!/bin/bash
#SBATCH --job-name=lynx_pipeline
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_pipeline-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_pipeline-%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"
LOG_DIR="${SCRATCH_DIR}/lynx_logs"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH_DIR}/results/lynx_pipeline}"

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

# Install base requirements + lynx pipeline extras
pip install -r "${CODE_DIR}/requirements.txt" -q
pip install -r "${CODE_DIR}/requirements_lynx.txt" -q

# Fauna3D runtime deps (if nvdiffrast is installed, Fauna will be used)
pip install hydra-core omegaconf einops imageio -q

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())')"
nvidia-smi

# Reduce CUDA memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Run pipeline ──────────────────────────────────────────────────────────────
cd "$CODE_DIR"

# Fusion weights (override via: --export=W_KP=0.3,W_EMB=0.5,W_STRUCT=0.2)
W_KP="${W_KP:-0.3}"
W_EMB="${W_EMB:-0.5}"
W_STRUCT="${W_STRUCT:-0.2}"
EROSION="${EROSION:-10}"
EMB_MODEL="${EMB_MODEL:-dinov2}"
EMB_CROP_MODE="${EMB_CROP_MODE:-none}"
EMB_MASK_BACKGROUND="${EMB_MASK_BACKGROUND:-1}"
STRUCT_BACKEND="${STRUCT_BACKEND:-fauna}"
DISK_MAX_KEYPOINTS="${DISK_MAX_KEYPOINTS:-4096}"
LIGHTGLUE_THRESHOLD="${LIGHTGLUE_THRESHOLD:-0.05}"
KEYPOINT_CANDIDATE_TOPK="${KEYPOINT_CANDIDATE_TOPK:-150}"
KEYPOINT_MIN_MATCHES="${KEYPOINT_MIN_MATCHES:-2}"

# Skip flags (set SKIP_SEG=1 or SKIP_KP=1 to skip expensive steps)
SKIP_SEG_FLAG=""
SKIP_KP_FLAG=""
EMB_MASK_FLAG=""
if [ "${SKIP_SEG:-0}" = "1" ]; then SKIP_SEG_FLAG="--skip-segmentation"; fi
if [ "${SKIP_KP:-0}" = "1" ]; then SKIP_KP_FLAG="--skip-keypoints"; fi
if [ "$EMB_MASK_BACKGROUND" = "0" ]; then EMB_MASK_FLAG="--no-emb-mask-background"; fi

echo "═══════════════════════════════════════════════"
echo "  Lynx Feature-Matching Pipeline"
echo "  Weights: kp=$W_KP  emb=$W_EMB  struct=$W_STRUCT"
echo "  Embedding model: $EMB_MODEL"
echo "  Embedding crop: $EMB_CROP_MODE"
echo "  Embedding mask background: $EMB_MASK_BACKGROUND"
echo "  Structure backend: $STRUCT_BACKEND"
echo "  DISK max keypoints: $DISK_MAX_KEYPOINTS"
echo "  LightGlue threshold: $LIGHTGLUE_THRESHOLD"
echo "  Keypoint candidate top-k: $KEYPOINT_CANDIDATE_TOPK"
echo "  Keypoint min matches: $KEYPOINT_MIN_MATCHES"
echo "  Erosion kernel: $EROSION"
echo "═══════════════════════════════════════════════"

PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" python -m lynx_pipeline.run_pipeline \
    --data-dir "$SCRATCH_DIR" \
    --metadata metadata.csv \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "${SCRATCH_DIR}/lynx_cache" \
    --device cuda \
    --batch-size 16 \
    --w-keypoint "$W_KP" \
    --w-embedding "$W_EMB" \
    --w-structure "$W_STRUCT" \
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
    $SKIP_KP_FLAG

echo "Done. Results in ${OUTPUT_DIR}/"
