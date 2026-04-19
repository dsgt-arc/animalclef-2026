#!/bin/bash
#SBATCH --job-name=uv_msrcr
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=1:30:00
#SBATCH --partition=gpu-a100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs/uv_msrcr-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs/uv_msrcr-%j.err

# Re-extract Fauna3D UV textures from MSRCR-enhanced nighttime images.
#
# Why A100?  Fauna3D needs ~16 GiB VRAM for inference.  V100-16GB machines are
# marginal; A100 (40 GiB) gives comfortable headroom.
#
# Environment variables (override at submission time):
#   BRIGHTNESS_THRESH  mean-brightness threshold for nighttime (default 80)
#   TEXTURE_RES        UV texture resolution (default 512)
#   SPLIT              which metadata split to process: train / test / all
#   SMOKE_TEST         if 1, only run on first 20 images to verify the pipeline
#   ENHANCE_ONLY       if 1, stop after writing enhanced images (skip Fauna3D)

set -euo pipefail

CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"

BRIGHTNESS_THRESH="${BRIGHTNESS_THRESH:-80}"
TEXTURE_RES="${TEXTURE_RES:-512}"
SPLIT="${SPLIT:-train}"
SMOKE_TEST="${SMOKE_TEST:-0}"
ENHANCE_ONLY="${ENHANCE_ONLY:-0}"
MAX_IMAGES="${MAX_IMAGES:-}"  # empty = all images
SPECIES="${SPECIES:-lynx}"

module purge
module load python/3.11
module load cuda/12.6.1

source "$VENV/bin/activate"

# Install any missing deps quietly
pip install hydra-core omegaconf einops imageio -q 2>/dev/null

echo "═══════════════════════════════════════════════"
echo "  UV MSRCR Extraction"
echo "  Split:              $SPLIT"
echo "  Brightness thresh:  $BRIGHTNESS_THRESH"
echo "  Texture resolution: $TEXTURE_RES"
echo "  Smoke test:         $SMOKE_TEST"
echo "  Enhance only:       $ENHANCE_ONLY"
echo "  Max images:         ${MAX_IMAGES:-all}"
echo "  Species:            $SPECIES"
echo "═══════════════════════════════════════════════"
hostname
date
nvidia-smi
echo ""

# Build extra flags
EXTRA_FLAGS="--skip-existing"

if [ "$SMOKE_TEST" = "1" ]; then
    EXTRA_FLAGS="$EXTRA_FLAGS --max-images 20"
elif [ -n "$MAX_IMAGES" ]; then
    EXTRA_FLAGS="$EXTRA_FLAGS --max-images $MAX_IMAGES"
fi

if [ "$ENHANCE_ONLY" = "1" ]; then
    EXTRA_FLAGS="$EXTRA_FLAGS --enhance-only"
fi

cd "$CODE_DIR"
PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" \
    python src/extract_uv_msrcr.py \
        --data-dir    "$SCRATCH_DIR" \
        --cache-dir   "${SCRATCH_DIR}/lynx_cache" \
        --output-uv-dir "${SCRATCH_DIR}/lynx_cache/uv_textures_msrcr" \
        --enhanced-img-dir "${SCRATCH_DIR}/lynx_cache/enhanced_images_msrcr" \
        --metadata    metadata.csv \
        --split       "$SPLIT" \
        --species     "$SPECIES" \
        --brightness-threshold "$BRIGHTNESS_THRESH" \
        --texture-resolution   "$TEXTURE_RES" \
        --device cuda \
        $EXTRA_FLAGS

echo ""
echo "=== Extraction complete ==="
date

# Quick coverage report
N_OUT=$(find "${SCRATCH_DIR}/lynx_cache/uv_textures_msrcr" -name "*_uv.npy" 2>/dev/null | wc -l)
echo "UV textures written: $N_OUT"
