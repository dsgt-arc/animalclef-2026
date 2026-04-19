#!/bin/bash
#SBATCH --job-name=lynx_fauna_uv
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_fauna_uv-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/lynx_fauna_uv-%j.err

set -euo pipefail

CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH_DIR}/results/fauna_uv_feasibility_v1}"

module purge
module load python/3.11
module load cuda/12.6.1

source "$VENV/bin/activate"
pip install --upgrade pip -q
pip install -r "${CODE_DIR}/requirements.txt" -q
pip install -r "${CODE_DIR}/requirements_lynx.txt" -q
pip install hydra-core omegaconf einops imageio -q

IDENTITIES="${IDENTITIES:-8}"
IMAGES_PER_IDENTITY="${IMAGES_PER_IDENTITY:-6}"
USE_MASKS_FLAG=""
if [ "${USE_MASKS:-1}" = "1" ]; then USE_MASKS_FLAG="--use-masks"; fi

echo "═══════════════════════════════════════════════"
echo "  Lynx Fauna Canonical Export"
echo "  Output: $OUTPUT_DIR"
echo "  Identities: $IDENTITIES"
echo "  Images per identity: $IMAGES_PER_IDENTITY"
echo "═══════════════════════════════════════════════"

cd "$CODE_DIR"
PYTHONPATH="${CODE_DIR}/src:${PYTHONPATH:-}" python src/export_lynx_fauna_canonical_subset.py \
    --data-dir "$SCRATCH_DIR" \
    --metadata metadata.csv \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "${SCRATCH_DIR}/lynx_cache" \
    --device cuda \
    --identities "$IDENTITIES" \
    --images-per-identity "$IMAGES_PER_IDENTITY" \
    $USE_MASKS_FLAG \
    --texture-resolution 512

echo "Done. Results in ${OUTPUT_DIR}/"