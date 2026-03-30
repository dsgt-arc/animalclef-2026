#!/bin/bash
#SBATCH --job-name=kpviz
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qinferno
#SBATCH --output=logs/kpviz-%j.out

# Usage:
#   cd users/anthony/experiments/005-keypoint-visualization
#   sbatch jobs/run-viz.sbatch
#
# Lightweight job: 5 images x 4 species x 3 extractors = 60 extractions.
# GPU accelerates SuperPoint/ALIKED inference. Should finish in ~5 min.

set -eu

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Keypoint Visualization"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)

# Model caches on scratch (not home)
export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

echo "Data dir: $DATA_DIR"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync
echo ""

# Run keypoint visualization
echo "=== Running kpviz ==="
uv run kpviz run \
    --data-root "$DATA_DIR" \
    --n-images 5 \
    --top-k 100 \
    --device cuda \
    --output-dir artifacts

echo ""
echo "=== Running analysis ==="
uv run kpviz analyze --output-dir artifacts

echo ""
echo "=== Compressing PNGs with oxipng ==="
find artifacts/ -name "*.png" -print0 | xargs -0 -P"${SLURM_CPUS_PER_TASK:-4}" oxipng -o4 -q
echo "Done."

echo ""
echo "=== Complete ==="
date

echo ""
echo "Outputs:"
find artifacts/ -name "*.png" | wc -l | xargs -I{} echo "  {} PNG files generated"
find artifacts/ -name "*.json" | wc -l | xargs -I{} echo "  {} JSON files generated"
ls -lhR artifacts/comparisons/ 2>/dev/null || echo "  (no comparisons found)"
ls -lh artifacts/analysis/ 2>/dev/null || echo "  (no analysis found)"
