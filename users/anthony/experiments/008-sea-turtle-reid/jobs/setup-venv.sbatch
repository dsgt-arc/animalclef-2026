#!/bin/bash
#SBATCH --job-name=turtle-setup
#SBATCH --output=logs/setup-%j.out
#SBATCH --error=logs/setup-%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

# Build a PERSISTENT venv on scratch with nvdiffrast + pytorch3d pre-compiled.
# Run once. All other jobs reuse this venv.
#
# Usage: sbatch jobs/setup-venv.sbatch

set -euo pipefail

EXP_DIR="$SLURM_SUBMIT_DIR"
VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"

mkdir -p "$EXP_DIR/logs"
module load cuda/12.6.1

echo "Building persistent venv at: $VENV"
export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$VENV"

cd "$EXP_DIR"
uv sync

echo "Installing setuptools + ninja..."
uv pip install --python "$VENV/bin/python" setuptools ninja

echo "Installing nvdiffrast (CUDA compilation)..."
uv pip install --python "$VENV/bin/python" --no-build-isolation \
    git+https://github.com/NVlabs/nvdiffrast

echo "Installing pytorch3d (CUDA compilation)..."
uv pip install --python "$VENV/bin/python" --no-build-isolation \
    git+https://github.com/facebookresearch/pytorch3d.git

echo "Verifying..."
"$VENV/bin/python" -c "
import nvdiffrast.torch as dr
ctx = dr.RasterizeCudaContext()
print('nvdiffrast OK')
import pytorch3d
print(f'pytorch3d {pytorch3d.__version__} OK')
import torch
print(f'torch {torch.__version__}, CUDA {torch.cuda.is_available()}')
"

echo "Done. Persistent venv ready at: $VENV"
