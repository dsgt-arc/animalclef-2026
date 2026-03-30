#!/bin/bash
#SBATCH --job-name=001-train-uv
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
#SBATCH -t120 -qembers
#SBATCH --output=logs/slurm-train-%A_%a.out

set -e

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

# Setup environment for PACE cluster
scratch_dir=$(realpath ~/scratch/animalclef-2026)
mkdir -p $scratch_dir

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export HF_HOME=$scratch_dir/.cache/huggingface
export TORCH_HOME=$scratch_dir/.cache/torch

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
mkdir -p artifacts logs

echo "Installing dependencies..."
uv sync

tb_dir="${scratch_dir}/artifacts/001-unwrapping/logs/tensorboard"
echo "TensorBoard log directory: ${tb_dir}"
echo "  View with: tensorboard --logdir ${tb_dir}"

echo "Training UV mapping networks (shard ${SLURM_ARRAY_TASK_ID}/10)..."
uv run python scripts/train_uv.py train \
    --shard-index "$SLURM_ARRAY_TASK_ID" \
    --num-shards 10 \
    --save-textures --verbose

echo "End: $(date)"
