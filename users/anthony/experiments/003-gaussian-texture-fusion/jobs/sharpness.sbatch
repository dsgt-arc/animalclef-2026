#!/bin/bash
#SBATCH --job-name=gf-sharpness
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=6 --mem-per-cpu=5G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -t30 -qembers
#SBATCH --output=logs/sharpness-%j.out

# Sharpness vs. N-views diagnostic: measures whether combining more
# surfel views causes spot smearing due to pose misalignment.
# Usage:
#   sbatch jobs/sharpness.sbatch                  # default lynx_006
#   sbatch jobs/sharpness.sbatch lynx_007         # specific identity
#   sbatch jobs/sharpness.sbatch lynx_006 hc      # high-contrast mode

set -eu

IDENTITY=${1:-lynx_006}
MODE=${2:-normal}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Diagnostic: Sharpness vs. N-views"
echo "Identity: ${IDENTITY}"
echo "=============================================="
date
echo ""

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Installing dependencies..."
uv sync
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" opencv-python-headless matplotlib
echo ""

HC_ARGS=""
OUT_SUFFIX=""
if [ "$MODE" = "hc" ]; then
    HC_ARGS="--high-contrast --contrast-gain 10"
    OUT_SUFFIX="_hc"
    echo "=== Running sharpness diagnostic (HIGH CONTRAST) ==="
else
    echo "=== Running sharpness diagnostic ==="
fi

OUT_DIR="artifacts/output/sharpness_diagnostic${OUT_SUFFIX}"

uv run python scripts/sharpness_vs_nviews.py \
    --identity "${IDENTITY}" \
    --surfels-dir artifacts/raw/surfels \
    --output "${OUT_DIR}" \
    --resolution 512 \
    --point-size 3 \
    --azimuth 45 \
    --elevation 15 \
    --n-trials 3 \
    --seed 42 \
    ${HC_ARGS}

echo ""
echo "=== Done ==="
date
echo ""
echo "Outputs:"
ls -lh ${OUT_DIR}/${IDENTITY}_* 2>/dev/null || echo "  (no output)"
