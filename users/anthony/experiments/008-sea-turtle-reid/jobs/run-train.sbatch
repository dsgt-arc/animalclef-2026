#!/bin/bash
#SBATCH --job-name=turtle-3d
#SBATCH --output=logs/train-%j.out
#SBATCH --error=logs/train-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-dsgt_clef2026

# Uses persistent venv built by setup-venv.sbatch

set -euo pipefail

EXP_DIR="$SLURM_SUBMIT_DIR"
REPO_ROOT="$(cd "$EXP_DIR/../../../.." && pwd)"
FAUNA_ROOT="$REPO_ROOT/vendor/3DAnimals"
VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"

mkdir -p "$EXP_DIR/logs"

# Symlink config + data into 3DAnimals tree
ln -sf "$EXP_DIR/config/train_magicpony_seaturtle.yaml" \
    "$FAUNA_ROOT/config/train_magicpony_seaturtle.yaml" 2>/dev/null || true

mkdir -p "$FAUNA_ROOT/data/magicpony/seaturtle"
# Remove symlink without following it (rm on the link itself, not the target)
if [ -L "$FAUNA_ROOT/data/magicpony/seaturtle/train" ]; then
    unlink "$FAUNA_ROOT/data/magicpony/seaturtle/train"
fi
ln -s "$EXP_DIR/artifacts/magicpony-data/train" \
    "$FAUNA_ROOT/data/magicpony/seaturtle/train"

# Ensure tets data exists
if [ ! -f "$FAUNA_ROOT/data/tets/128_tets.npz" ]; then
    echo "Downloading tetrahedral grids..."
    cd "$FAUNA_ROOT/data/tets" && sh download_tets.sh
fi

# Run from 3DAnimals root (required for tets data + Hydra config path)
cd "$FAUNA_ROOT"

"$VENV/bin/python" run.py \
    --config-name train_magicpony_seaturtle \
    dataset.train_data_dir=data/magicpony/seaturtle/train \
    checkpoint_dir="$EXP_DIR/artifacts/models/magicpony-smoke" \
    "$@"
