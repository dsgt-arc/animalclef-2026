#!/bin/bash
#SBATCH --job-name=turtle-3d
#SBATCH --output=logs/train-%j.out
#SBATCH --error=logs/train-%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-dsgt_clef2026

set -euo pipefail

EXP_DIR="$SLURM_SUBMIT_DIR"
REPO_ROOT="$(cd "$EXP_DIR/../../../.." && pwd)"
FAUNA_ROOT="$REPO_ROOT/vendor/3DAnimals"

mkdir -p "$EXP_DIR/logs"

# Install 3DAnimals dependencies into ephemeral venv
export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$TMPDIR/.venv"

# Install from our pyproject.toml first (gets torch, etc.)
cd "$EXP_DIR"
uv sync

# Install 3DAnimals extra deps that aren't in our pyproject.toml
uv pip install --python "$TMPDIR/.venv/bin/python" \
    hydra-core omegaconf accelerate \
    nvdiffrast pytorch3d einops opencv-python wandb

# Symlink our config into 3DAnimals config dir so Hydra can find it
ln -sf "$EXP_DIR/config/train_magicpony_seaturtle.yaml" \
    "$FAUNA_ROOT/config/train_magicpony_seaturtle.yaml"

# Symlink data into 3DAnimals data dir
mkdir -p "$FAUNA_ROOT/data/magicpony/seaturtle"
ln -sf "$EXP_DIR/artifacts/magicpony-data/train" \
    "$FAUNA_ROOT/data/magicpony/seaturtle/train"

# Run from 3DAnimals root (required for tets data + Hydra config path)
cd "$FAUNA_ROOT"

# Override data path and checkpoint dir to point back to our experiment
uv run --python "$TMPDIR/.venv/bin/python" python run.py \
    --config-name train_magicpony_seaturtle \
    dataset.train_data_dir=data/magicpony/seaturtle/train \
    checkpoint_dir="$EXP_DIR/artifacts/models/magicpony-smoke" \
    "$@"
