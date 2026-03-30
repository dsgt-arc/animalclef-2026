#!/bin/bash
#SBATCH --job-name=turtle-render
#SBATCH --output=logs/render-%j.out
#SBATCH --error=logs/render-%j.err
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

# Uses persistent venv built by setup-venv.sbatch
# Skips the 7-minute CUDA compilation on every run.

set -euo pipefail

EXP_DIR="$SLURM_SUBMIT_DIR"
REPO_ROOT="$(cd "$EXP_DIR/../../../.." && pwd)"
FAUNA_ROOT="$REPO_ROOT/vendor/3DAnimals"
VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"

mkdir -p "$EXP_DIR/logs"

# Ensure config symlink exists
ln -sf "$EXP_DIR/config/train_magicpony_seaturtle.yaml" \
    "$FAUNA_ROOT/config/train_magicpony_seaturtle.yaml" 2>/dev/null || true

"$VENV/bin/python" scripts/render_canonical_mesh.py "$@"
