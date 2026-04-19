#!/bin/bash
#SBATCH --job-name=uv_sam2
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --partition=gpu-a100
#SBATCH --qos=embers
#SBATCH --output=slurm/logs/uv_sam2-%j.out
#SBATCH --error=slurm/logs/uv_sam2-%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
DATA_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${DATA_DIR}/.venv"
CACHE_DIR="${DATA_DIR}/lynx_cache"

# ── SAM 2 checkpoint ──────────────────────────────────────────────────────────
# Uses sam2.1_hiera_large — best quality, ~900 MB.
# Downloaded once to scratch; reused across jobs.
SAM2_CKPT_DIR="${DATA_DIR}/sam2_checkpoints"
SAM2_CKPT="${SAM2_CKPT_DIR}/sam2.1_hiera_large.pt"

mkdir -p "${SAM2_CKPT_DIR}"
if [ ! -f "${SAM2_CKPT}" ]; then
    echo "[setup] Downloading SAM 2 checkpoint (~900 MB)..."
    wget -q --show-progress \
        -O "${SAM2_CKPT}" \
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
    echo "[setup] Checkpoint downloaded."
else
    echo "[setup] SAM 2 checkpoint already present."
fi

# ── Env vars ──────────────────────────────────────────────────────────────────
# SMOKE_TEST=1   → only 20 images, SAM 2 phase only (--sam2-only)
# MAX_IMAGES=N   → process first N images
# SPECIES        → species filter (default: lynx)
# SPLIT          → data split (default: train)
# BRIGHTNESS_THRESH → nighttime threshold (default: 80)

SMOKE_TEST="${SMOKE_TEST:-0}"
MAX_IMAGES="${MAX_IMAGES:-}"
SPECIES="${SPECIES:-lynx}"
SPLIT="${SPLIT:-train}"
BRIGHTNESS_THRESH="${BRIGHTNESS_THRESH:-80}"
POINTS_PER_SIDE="${POINTS_PER_SIDE:-32}"

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load python/3.11
module load cuda/12.6.1

source "${VENV}/bin/activate"
pip install --upgrade pip -q
pip install -r "${CODE_DIR}/requirements.txt" -q

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "cuda:", torch.cuda.is_available())')"
nvidia-smi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Build command ─────────────────────────────────────────────────────────────
cd "${CODE_DIR}"
mkdir -p slurm/logs

CMD="python src/extract_uv_sam2.py \
    --data-dir ${DATA_DIR} \
    --cache-dir ${CACHE_DIR} \
    --sam2-checkpoint ${SAM2_CKPT} \
    --species ${SPECIES} \
    --split ${SPLIT} \
    --brightness-threshold ${BRIGHTNESS_THRESH} \
    --points-per-side ${POINTS_PER_SIDE} \
    --device cuda \
    --skip-existing"

if [ "${SMOKE_TEST}" = "1" ]; then
    echo "[run] SMOKE TEST: 20 images, SAM 2 phase only"
    CMD="${CMD} --max-images 20 --sam2-only"
elif [ -n "${MAX_IMAGES}" ]; then
    echo "[run] MAX_IMAGES=${MAX_IMAGES}"
    CMD="${CMD} --max-images ${MAX_IMAGES}"
fi

echo "═══════════════════════════════════════════════"
echo "  SAM 2 + MSRCR UV Extraction"
echo "  Species:    ${SPECIES}"
echo "  Split:      ${SPLIT}"
echo "  Smoke test: ${SMOKE_TEST}"
echo "  Checkpoint: ${SAM2_CKPT}"
echo "  Output:     ${CACHE_DIR}/uv_textures_sam2_msrcr/"
echo "═══════════════════════════════════════════════"

eval ${CMD}
