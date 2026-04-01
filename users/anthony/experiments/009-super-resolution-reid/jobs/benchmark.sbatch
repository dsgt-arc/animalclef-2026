#!/bin/bash
#SBATCH --job-name=sr-benchmark
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -t 180 -q inferno
#SBATCH --output=logs/benchmark-%j.out
#SBATCH --error=logs/benchmark-%j.err

# Phase 3: Benchmark DRCT SR quality with multiple degradations.
# ~200 images × 3 target sizes × 6 degradations × multi-pass SR ≈ ~60-90 min.

set -eu

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"
module load cuda/12.6.1

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs artifacts/benchmark

scratch_dir=$(realpath ~/scratch/animalclef-2026)
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy
export HF_HOME="${scratch_dir}/.cache/huggingface"
export TORCH_HOME="${scratch_dir}/.cache/torch"

DATA_DIR="${scratch_dir}/data/animal-clef-2026"

echo "Installing dependencies..."
uv sync

echo "Running benchmark..."
uv run python scripts/benchmark_sr.py \
    --data-root "$DATA_DIR" \
    --n-samples 200 \
    "$@"

echo ""
echo "=== Complete ==="
echo "End: $(date)"
