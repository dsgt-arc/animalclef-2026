#!/bin/bash
#SBATCH --job-name=turtle-dome
#SBATCH --output=logs/train-dome-%j.out
#SBATCH --error=logs/train-dome-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

# Quarter-dome turtle SDF training (v4).
# Uses 4-param open dome instead of 9-param full ellipsoid.

set -euo pipefail

EXP_DIR="$SLURM_SUBMIT_DIR"
REPO_ROOT="$(cd "$EXP_DIR/../../../.." && pwd)"
FAUNA_ROOT="$REPO_ROOT/vendor/3DAnimals"
VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"

mkdir -p "$EXP_DIR/logs"

# Symlink config + padded data into vendor tree
ln -sfn "$EXP_DIR/config/train_turtle_constrained.yaml" \
    "$FAUNA_ROOT/config/train_turtle_constrained.yaml"
mkdir -p "$FAUNA_ROOT/data/magicpony/seaturtle-padded"
ln -sfn "$EXP_DIR/artifacts/magicpony-data-padded/train" \
    "$FAUNA_ROOT/data/magicpony/seaturtle-padded/train"

# Ensure tets data exists
if [ ! -f "$FAUNA_ROOT/data/tets/64_tets.npz" ]; then
    echo "Downloading tetrahedral grids..."
    cd "$FAUNA_ROOT/data/tets" && sh download_tets.sh
fi

# Run training (script handles sys.path and cwd)
"$VENV/bin/python" "$EXP_DIR/scripts/train_dome.py" \
    dataset.train_data_dir=data/magicpony/seaturtle-padded/train \
    checkpoint_dir="$EXP_DIR/artifacts/models/turtle-dome-v2" \
    "$@"
