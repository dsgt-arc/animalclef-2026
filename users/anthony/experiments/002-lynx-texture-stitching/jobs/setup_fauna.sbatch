#!/bin/bash
#SBATCH --job-name=setup-fauna
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=8G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -q embers
#SBATCH -t120
#SBATCH --output=logs/setup-fauna-%j.out

# Usage: sbatch jobs/setup_fauna.sbatch
#
# Downloads Fauna checkpoint and installs nvdiffrast
# Run this once before running inference tests

set -eu

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}
REPO_ROOT=$(git rev-parse --show-toplevel)

echo "=============================================="
echo "Job: Setup Fauna Dependencies"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Paths
FAUNA_ROOT="${REPO_ROOT}/vendor/3DAnimals"
CHECKPOINT_DIR="${FAUNA_ROOT}/results/fauna"
CHECKPOINT_FILE="${CHECKPOINT_DIR}/pretrained_fauna/pretrained_fauna.pth"

# Install venv to TMPDIR for fast I/O
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Fauna root: $FAUNA_ROOT"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Load CUDA 12.6 to match PyTorch's CUDA version
module load cuda/12.6.1
echo "CUDA: $(nvcc --version | grep release)"

# ============================================
# 1. Download Fauna checkpoint if needed
# ============================================
echo "=== Step 1: Fauna Checkpoint ==="

if [ -f "$CHECKPOINT_FILE" ]; then
    echo "Checkpoint already exists: $CHECKPOINT_FILE"
else
    echo "Downloading Fauna pretrained model..."
    cd "$CHECKPOINT_DIR"

    if [ ! -f "pretrained_fauna.zip" ]; then
        wget -q --show-progress https://download.cs.stanford.edu/viscam/3DAnimals/models/fauna/pretrained_fauna.zip
    fi

    echo "Extracting..."
    unzip -q -o pretrained_fauna.zip

    if [ -f "$CHECKPOINT_FILE" ]; then
        echo "Checkpoint downloaded successfully"
        rm -f pretrained_fauna.zip
    else
        echo "ERROR: Checkpoint not found after extraction"
        ls -la
        exit 1
    fi
fi

# Also download tetrahedral grids if needed
TETS_DIR="${FAUNA_ROOT}/data/tets"
if [ ! -f "${TETS_DIR}/128_tets.npz" ]; then
    echo ""
    echo "Downloading tetrahedral grids..."
    cd "$TETS_DIR"
    sh download_tets.sh
fi

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}

# ============================================
# 2. Install dependencies including nvdiffrast
# ============================================
echo ""
echo "=== Step 2: Install Dependencies ==="

# Sync base dependencies
uv sync

# Install CUDA extensions (nvdiffrast and pytorch3d)
echo "Installing nvdiffrast..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast

echo "Installing pytorch3d..."
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git

# Verify nvdiffrast
echo ""
echo "Verifying nvdiffrast installation..."
uv run python -c "
import nvdiffrast.torch as dr
ctx = dr.RasterizeCudaContext()
print('nvdiffrast OK - CUDA context created')
"

# ============================================
# 3. Verify Fauna imports
# ============================================
echo ""
echo "=== Step 3: Verify Fauna Imports ==="

uv run python -c "
import sys
sys.path.insert(0, '${FAUNA_ROOT}')

from model import build_model
print('Fauna model import OK')

from model.render.render import render_uv
print('Fauna render import OK')

from omegaconf import OmegaConf
cfg = OmegaConf.load('${FAUNA_ROOT}/config/test_fauna.yaml')
print(f'Fauna config loaded: {cfg.model.name}')
"

echo ""
echo "=== Setup Complete ==="
date
echo ""
echo "Checkpoint: $CHECKPOINT_FILE"
ls -lh "$CHECKPOINT_FILE"
