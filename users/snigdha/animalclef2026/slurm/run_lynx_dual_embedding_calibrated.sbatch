#!/bin/bash
#SBATCH --job-name=lynx_dual_cal
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_dual_cal-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_dual_cal-%j.err

set -euo pipefail

CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"
LOG_DIR="${SCRATCH_DIR}/lynx_logs"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH_DIR}/results/lynx_dual_embedding_calibrated}"

mkdir -p "$LOG_DIR"
mkdir -p "${SCRATCH_DIR}/lynx_cache"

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

PRIMARY_MODEL="${PRIMARY_MODEL:-miewid-msv3}"
SECONDARY_MODEL="${SECONDARY_MODEL:-megadescriptor-l-384}"
EMB_CROP_MODE="${EMB_CROP_MODE:-torso}"
EMB_MASK_BACKGROUND="${EMB_MASK_BACKGROUND:-0}"
PRIMARY_WEIGHT="${PRIMARY_WEIGHT:-0.5}"
SECONDARY_WEIGHT="${SECONDARY_WEIGHT:-0.5}"
LOCAL_WEIGHT="${LOCAL_WEIGHT:-0.0}"
CALIBRATION_METHOD="${CALIBRATION_METHOD:-isotonic}"
EROSION="${EROSION:-10}"
DISK_MAX_KEYPOINTS="${DISK_MAX_KEYPOINTS:-4096}"
LIGHTGLUE_THRESHOLD="${LIGHTGLUE_THRESHOLD:-0.05}"
KEYPOINT_CANDIDATE_TOPK="${KEYPOINT_CANDIDATE_TOPK:-150}"
KEYPOINT_MIN_MATCHES="${KEYPOINT_MIN_MATCHES:-2}"
MAX_POSITIVE_PAIRS="${MAX_POSITIVE_PAIRS:-100000}"
MAX_NEGATIVE_PAIRS="${MAX_NEGATIVE_PAIRS:-100000}"

EMB_MASK_FLAG=""
if [ "$EMB_MASK_BACKGROUND" = "0" ]; then EMB_MASK_FLAG="--no-emb-mask-background"; fi

echo "═══════════════════════════════════════════════"
echo "  Lynx Dual-Embedding Calibrated Experiment"
echo "  Primary model: $PRIMARY_MODEL"
echo "  Secondary model: $SECONDARY_MODEL"
echo "  Crop: $EMB_CROP_MODE"
echo "  Embedding mask background: $EMB_MASK_BACKGROUND"
echo "  Weights: primary=$PRIMARY_WEIGHT secondary=$SECONDARY_WEIGHT local=$LOCAL_WEIGHT"
echo "  Calibration: $CALIBRATION_METHOD"
echo "  Erosion kernel: $EROSION"
echo "  DISK max keypoints: $DISK_MAX_KEYPOINTS"
echo "  LightGlue threshold: $LIGHTGLUE_THRESHOLD"
echo "  Keypoint candidate top-k: $KEYPOINT_CANDIDATE_TOPK"
echo "  Keypoint min matches: $KEYPOINT_MIN_MATCHES"
echo "═══════════════════════════════════════════════"

cd "$CODE_DIR"
PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" python src/run_lynx_dual_embedding_calibrated.py \
    --data-dir "$SCRATCH_DIR" \
    --metadata metadata.csv \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "${SCRATCH_DIR}/lynx_cache" \
    --device cuda \
    --batch-size 16 \
    --primary-model "$PRIMARY_MODEL" \
    --secondary-model "$SECONDARY_MODEL" \
    --emb-crop-mode "$EMB_CROP_MODE" \
    $EMB_MASK_FLAG \
    --primary-weight "$PRIMARY_WEIGHT" \
    --secondary-weight "$SECONDARY_WEIGHT" \
    --local-weight "$LOCAL_WEIGHT" \
    --calibration-method "$CALIBRATION_METHOD" \
    --erosion-kernel "$EROSION" \
    --disk-max-keypoints "$DISK_MAX_KEYPOINTS" \
    --lightglue-threshold "$LIGHTGLUE_THRESHOLD" \
    --keypoint-candidate-topk "$KEYPOINT_CANDIDATE_TOPK" \
    --keypoint-min-matches "$KEYPOINT_MIN_MATCHES" \
    --max-positive-pairs "$MAX_POSITIVE_PAIRS" \
    --max-negative-pairs "$MAX_NEGATIVE_PAIRS"

echo "Done. Results in ${OUTPUT_DIR}/"