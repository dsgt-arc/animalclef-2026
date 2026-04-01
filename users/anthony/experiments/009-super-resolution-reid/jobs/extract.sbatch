#!/bin/bash
#SBATCH --job-name=sr-extract
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -t 120 -q inferno
#SBATCH --output=logs/extract-%j.out
#SBATCH --error=logs/extract-%j.err

set -eu

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"
module load cuda/12.6.1
nvidia-smi

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs artifacts/embeddings

# Setup environment
scratch_dir=$(realpath ~/scratch/animalclef-2026)
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy
export HF_HOME="${scratch_dir}/.cache/huggingface"
export TORCH_HOME="${scratch_dir}/.cache/torch"

DATA_DIR="${scratch_dir}/data/animal-clef-2026"

echo "Data root: $DATA_DIR"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

echo "Installing dependencies..."
uv sync

echo "Extracting embeddings (original + SR)..."
uv run python scripts/extract_embeddings.py "$DATA_DIR" "$@"

echo ""
echo "=== Complete ==="
ls -lh artifacts/embeddings/*.npz 2>/dev/null || echo "(no embeddings)"
echo "End: $(date)"
